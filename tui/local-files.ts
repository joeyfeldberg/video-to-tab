import { readdir, stat } from "node:fs/promises";
import { extname, join } from "node:path";

const videoExtensions = new Set(".mp4 .mov .mkv .webm .avi .m4v .mpg .mpeg .m2v .mts .m2ts .ts .vob .ogv .wmv .flv .3gp .3g2 .mxf .asf".split(" "));
const byName = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });

export type LocalEntry = { value: string; label: string; directory: boolean; video: boolean };

export async function readFolder(path: string): Promise<LocalEntry[]> {
  const entries = await readdir(path, { withFileTypes: true });
  const items: LocalEntry[] = [];
  for (const entry of entries) {
    // Dirents handle ordinary files in one read. Follow links so mounted media
    // folders and linked recordings can be opened through their displayed paths.
    const kind = entry.isSymbolicLink() ? await stat(join(path, entry.name)).catch(() => undefined) : entry;
    if (!kind || !(kind.isDirectory() || kind.isFile())) continue;
    const directory = kind.isDirectory();
    const name = entry.name.replace(/[\x00-\x1f\x7f-\x9f]/g, "�");
    items.push({
      value: entry.name, label: directory ? name + "/" : name,
      directory, video: !directory && videoExtensions.has(extname(entry.name).toLowerCase()),
    });
  }
  return items.sort((a, b) => Number(b.directory) - Number(a.directory) || byName.compare(a.value, b.value));
}
