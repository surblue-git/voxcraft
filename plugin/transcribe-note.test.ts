import { strict as assert } from "assert";
import type { Vault } from "obsidian";
import { audioMemoFolder, audioMemoTitle, createAudioMemo } from "./transcribe-note";

async function run(): Promise<void> {
    const date = new Date(2026, 8, 18, 9, 5, 7);
    assert.equal(audioMemoTitle(date), "2026-09-18 09-05-07");
    assert.equal(audioMemoFolder(" メモ\\音声/ "), "メモ/音声");
    for (const folder of ["../outside", "a/../b", "C:\\notes", "/root", "a/./b"]) {
        assert.throws(() => audioMemoFolder(folder));
    }
    const files = new Map<string, object>();
    const vault = {
        getAbstractFileByPath: (path: string) => files.get(path) ?? null,
        createFolder: async (path: string) => { files.set(path, { children: [] }); },
        create: async (path: string, text: string) => {
            assert(!files.has(path), "existing note must not be overwritten");
            const file = { path, text };
            files.set(path, file);
            return file;
        },
    } as unknown as Vault;
    const first = await createAudioMemo(vault, "取材/音声", date);
    const second = await createAudioMemo(vault, "取材/音声", date);
    assert.equal(first.path, "取材/音声/2026-09-18 09-05-07.md");
    assert.equal(second.path, "取材/音声/2026-09-18 09-05-07 (2).md");
    assert.equal((await createAudioMemo(vault, "", date)).path, "2026-09-18 09-05-07.md");
    await assert.rejects(createAudioMemo(vault, first.path, date), /フォルダではありません/);
    console.log("transcribe-note tests passed");
}
void run();
