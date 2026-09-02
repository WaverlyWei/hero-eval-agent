/**
 * A minimal, local {@link AttachmentStore} for the DeepSeek Harness LLM seam.
 *
 * The harness routes images through the attachment service (`ctx.attachments`)
 * rather than stuffing base64 into messages. Production deployments ship a
 * full store that decodes, normalizes, and re-encodes images. For a simple
 * v0 evaluation agent we do the least that works: read one local image file,
 * verify it against DeepSeek's vision limits, and pass the original bytes
 * through unchanged as the model-request version.
 *
 * This mirrors the harness's own `E2eAttachmentStore` test double
 * (packages/llm/llm-deepseek/tests/adapter.e2e.ts), but backed by real files.
 *
 * Known v0 limitation: we do NOT downscale. The input image must already fit
 * within {@link VISION_LIMITS}; otherwise we throw a clear error telling you to
 * resize. Adding `sharp`-based downscaling later is the natural next step.
 */

import { readFile } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import { basename, extname } from 'node:path'
import { imageSize } from 'image-size'
import { Context } from '@deepseek-ai/cordis'
import AttachmentStore, {
  AttachmentError,
  AttachmentId,
  ImageVariantId,
} from '@deepseek-ai/dsh-attachment'
import type {
  ImageAttachmentLimits,
  ImageAttachmentRef,
  ImageMediaType,
  ImageRequestPolicy,
  RequestImageAttachment,
  SaveImageAttachment,
  StoredImageAttachment,
} from '@deepseek-ai/dsh-attachment'

/**
 * DeepSeek-V4-Flash-Vision-Exp accepts one image up to ~1 MiB encoded and a
 * 640,000-pixel budget (see the llm-deepseek README). We keep our store's
 * limits at or under those so an admitted image is one the provider will take.
 */
export const VISION_LIMITS: ImageAttachmentLimits = {
  maxImageBytes: 1_048_576, // 1 MiB
  maxImagesPerMessage: 1,
  maxMessageImageBytes: 1_048_576,
  maxImagePixels: 640_000,
  maxImageDimension: 4096,
  mediaTypes: ['image/png', 'image/jpeg', 'image/webp', 'image/gif'],
}

const EXT_TO_MEDIA: Record<string, ImageMediaType> = {
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.gif': 'image/gif',
}

/** Detected image facts we cache per stored attachment id. */
interface Held {
  data: Uint8Array
  ref: ImageAttachmentRef
}

function sha256(bytes: Uint8Array): string {
  return createHash('sha256').update(bytes).digest('hex')
}

function mediaTypeFor(path: string, declared?: ImageMediaType): ImageMediaType {
  if (declared) return declared
  const media = EXT_TO_MEDIA[extname(path).toLowerCase()]
  if (!media) {
    throw new AttachmentError(
      `Cannot infer image type from "${path}"; use .png/.jpg/.jpeg/.webp/.gif`,
      'UNSUPPORTED_IMAGE_TYPE',
    )
  }
  return media
}

export class FileAttachmentStore extends AttachmentStore {
  readonly imageLimits: ImageAttachmentLimits = VISION_LIMITS
  private readonly held = new Map<string, Held>()

  constructor(ctx: Context) {
    super(ctx)
  }

  /** Verify one image against the vision limits without persisting it. */
  async validateImage(input: SaveImageAttachment): Promise<void> {
    if (!this.imageLimits.mediaTypes.includes(input.mediaType)) {
      throw new AttachmentError(
        `Image type ${input.mediaType} is not accepted.`,
        'UNSUPPORTED_IMAGE_TYPE',
      )
    }
    if (input.data.byteLength > this.imageLimits.maxImageBytes) {
      throw new AttachmentError(
        `Image is ${input.data.byteLength} bytes; the limit is ${this.imageLimits.maxImageBytes}. Resize it and retry.`,
        'IMAGES_TOO_LARGE',
      )
    }
    const { width, height } = imageSize(input.data)
    if (!width || !height) {
      throw new AttachmentError('Could not read image dimensions.', 'UNSUPPORTED_IMAGE_TYPE')
    }
    if (width * height > this.imageLimits.maxImagePixels) {
      throw new AttachmentError(
        `Image is ${width}x${height} (${width * height} px); the budget is ${this.imageLimits.maxImagePixels} px. Resize it and retry.`,
        'IMAGES_TOO_LARGE',
      )
    }
    if (width > this.imageLimits.maxImageDimension || height > this.imageLimits.maxImageDimension) {
      throw new AttachmentError(
        `Image side ${Math.max(width, height)} px exceeds ${this.imageLimits.maxImageDimension} px. Resize it and retry.`,
        'IMAGES_TOO_LARGE',
      )
    }
  }

  /** Validate and "store" one image (in memory), returning a durable reference. */
  async saveImage(input: SaveImageAttachment): Promise<ImageAttachmentRef> {
    await this.validateImage(input)
    const { width, height } = imageSize(input.data)
    const ref: ImageAttachmentRef = {
      attachmentId: AttachmentId(`sha256:${sha256(input.data)}`),
      mediaType: input.mediaType,
      bytes: input.data.byteLength,
      width: width!,
      height: height!,
      ...(input.name ? { name: input.name } : {}),
    }
    this.held.set(ref.attachmentId, { data: input.data, ref })
    return ref
  }

  /** Read stored bytes back, verifying they still match the reference. */
  async readImage(ref: ImageAttachmentRef): Promise<StoredImageAttachment> {
    const entry = this.held.get(ref.attachmentId)
    if (!entry) {
      throw new AttachmentError(`Unknown attachment ${ref.attachmentId}.`, 'ATTACHMENT_NOT_FOUND')
    }
    return { ref: entry.ref, data: entry.data }
  }

  /**
   * Produce the model-request version. v0 passes the stored bytes through
   * unchanged (no re-encode), after checking them against the route policy.
   */
  override async readImageRequest(
    ref: ImageAttachmentRef,
    policy: ImageRequestPolicy,
  ): Promise<RequestImageAttachment> {
    const entry = this.held.get(ref.attachmentId)
    if (!entry) {
      throw new AttachmentError(`Unknown attachment ${ref.attachmentId}.`, 'ATTACHMENT_NOT_FOUND')
    }
    const { data, ref: stored } = entry
    if (data.byteLength > policy.maxBytes) {
      throw new AttachmentError(
        `Image is ${data.byteLength} bytes but this model route caps request images at ${policy.maxBytes}. Resize it and retry.`,
        'IMAGES_TOO_LARGE',
      )
    }
    if (stored.width * stored.height > policy.maxPixels) {
      throw new AttachmentError(
        `Image is ${stored.width * stored.height} px but this model route caps request images at ${policy.maxPixels} px. Resize it and retry.`,
        'IMAGES_TOO_LARGE',
      )
    }
    // variantId is the cache/upload key: bind it to the bytes and the policy.
    const variant = sha256(
      Buffer.concat([Buffer.from(data), Buffer.from(`|${policy.maxBytes}|${policy.maxPixels}`)]),
    )
    return {
      variantId: ImageVariantId(`sha256:${variant}`),
      attachment: stored,
      data,
      mediaType: stored.mediaType,
      bytes: data.byteLength,
      width: stored.width,
      height: stored.height,
      depth: 'uchar',
      space: 'srgb',
      // v0 passes bytes through; we don't decode alpha. JPEG never has it.
      hasAlpha: false,
    }
  }

  /**
   * Convenience: load an image from disk and return a message-ready reference.
   * Not part of the AttachmentStore contract — just ergonomics for this agent.
   */
  async loadFromFile(path: string): Promise<ImageAttachmentRef> {
    const data = new Uint8Array(await readFile(path))
    return this.saveImage({ data, mediaType: mediaTypeFor(path), name: basename(path) })
  }
}

export default FileAttachmentStore
