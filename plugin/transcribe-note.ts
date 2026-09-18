import type { TFile, Vault } from "obsidian";

export function audioMemoFolder(value: string): string {
    const path = value.trim().replace(/\\/g, "/");
    if (path.startsWith("/") || /[:*?"<>|]/.test(path) ||
        path.split("/").some((part) => part === "." || part === "..")) {
        throw new Error("保存先にはVault内のフォルダを指定してください。");
    }
    return path.split("/").filter(Boolean).join("/");
}

export function audioMemoTitle(date: Date): string {
    const pad = (n: number) => String(n).padStart(2, "0");
    return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}-${pad(date.getMinutes())}-${pad(date.getSeconds())}`;
}

export async function createAudioMemo(vault: Vault, folder: string, date = new Date()): Promise<TFile> {
    const dir = audioMemoFolder(folder);
    let parent = "";
    for (const part of dir.split("/").filter(Boolean)) {
        parent = parent ? `${parent}/${part}` : part;
        const existing = vault.getAbstractFileByPath(parent);
        if (!existing) await vault.createFolder(parent);
        else if (!("children" in existing)) throw new Error(`保存先「${parent}」はフォルダではありません。`);
    }
    const title = audioMemoTitle(date);
    const base = dir ? `${dir}/${title}` : title;
    let path = `${base}.md`;
    for (let suffix = 2; vault.getAbstractFileByPath(path); suffix += 1) {
        path = `${base} (${suffix}).md`;
    }
    return vault.create(path, "");
}
