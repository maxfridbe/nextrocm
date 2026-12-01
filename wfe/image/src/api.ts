/** The only module that talks to the server: its routes' typed client (src/gen/routes.ts). */
import { routes } from "./gen/routes.js";
import type { ImageEditBody, ImageGenerateBody } from "./gen/routes.js";
import type { GenAnswer, Picture } from "./types.js";

/** A server path made relative to the page, so the page works on its server's own port and through the front door
 *  (`/open/<id>/`) alike; a link the server made absolute (from the Host it was asked on) keeps only its path. */
export function here(u: string): string {
  if (/^(data|blob):/.test(u)) return u;
  const p = /^https?:\/\//.test(u) ? new URL(u).pathname : u;
  // Absolute worker links may include the front door page prefix.
  const local = p.replace(/^\/?open\/[^/]+\//, "");
  const file = /^\/?v1\/[^/]+\/files\/(.+)$/.exec(local);
  if (file) return `internal_api/files/${file[1]}`;
  const voice = /^\/?v1\/audio\/voices\/(.+)$/.exec(local);
  if (voice) return `internal_api/voices/${voice[1]}`;
  return local.startsWith("/") ? local.slice(1) : local;
}

const r = routes();

export const api = {
  info: r.info,
  progress: r.progress,
  gpu: r.gpu,
  upscale: r.upscale,
  vectorize: r.vectorize,
  removeBackground: r.removeBackground,
  /** Include the loaded model's picture work; SVG history may contain metadata only. */
  history: async (): Promise<Picture[]> =>
    (await r.history()).data.filter((p) => (!p.kind && !!p.url) || p.kind === "upscale" || p.kind === "vectorize" || p.kind === "cutout").map((p) => ({
      kind: p.kind === "upscale" || p.kind === "vectorize" || p.kind === "cutout" ? p.kind : undefined,
      url: here(p.url ?? ""), prompt: p.prompt, seed: p.seed ?? 0, steps: p.steps ?? 0, width: p.width ?? 0, height: p.height ?? 0,
      loras: p.loras ?? [], seconds: p.seconds, wh: p.wh, pictures: p.pictures ?? undefined, created: p.created,
    })),

  /** OpenAI's images endpoint (an edit: the edits one, its pictures as data URLs), with our fields; an error carries
   *  the server's message. */
  async generate(body: ImageGenerateBody & Partial<ImageEditBody>, edit = false): Promise<GenAnswer> {
    const j = edit ? await r.edits({ ...body, images: body.images ?? [] }) : await r.generations(body);
    for (const d of j.data ?? []) if (d.url) d.url = here(d.url);
    return j;
  },
};
