// ストリーミング速報の専用ペイン（右サイドバー）。
//
// ステータスバー表示は末尾60字の1行で、選択・コピー・前後文脈の確認ができない。
// 取材中の「読み返し」「数字・人名の即時確認」には時系列で残る一覧が要るため、
// 確定セグメントを蓄積して表示する。表示専用で、本文ノートには入らない
// （本文は従来どおり chunk / refinement が担う）。
//
// 翻訳（英→日など）は別段階: ここでは確定セグメントを store に積むところまで。
// store.onFinal にローカルLLM翻訳を差し込む設計とし、ペインはセグメント単位で
// 追加テキスト（訳文）を表示できる形にしておく。
import { ItemView, WorkspaceLeaf } from "obsidian";

export const STREAM_VIEW_TYPE = "voxcraft-stream";

export interface StreamSegment {
    text: string;
    /** 到着時刻の表示（HH:MM:SS）。音声位置ではなく壁時計。 */
    timeLabel: string;
    /** 将来の翻訳表示用。未実装時点では常に空。 */
    translation?: string;
}

const MAX_SEGMENTS = 200;

export class StreamStore {
    segments: StreamSegment[] = [];
    provisional = "";
    onFinal?: (segment: StreamSegment) => void;
    private listeners = new Set<() => void>();

    subscribe(fn: () => void): () => void {
        this.listeners.add(fn);
        return () => this.listeners.delete(fn);
    }

    private emit(): void {
        for (const fn of this.listeners) fn();
    }

    appendFinal(text: string): void {
        const trimmed = text.trim();
        if (!trimmed) return;
        const now = new Date();
        const pad = (n: number) => String(n).padStart(2, "0");
        const segment: StreamSegment = {
            text: trimmed,
            timeLabel: `${pad(now.getHours())}:${pad(now.getMinutes())}:${pad(now.getSeconds())}`,
        };
        this.segments.push(segment);
        if (this.segments.length > MAX_SEGMENTS) {
            this.segments.splice(0, this.segments.length - MAX_SEGMENTS);
        }
        this.provisional = "";
        this.emit();
        this.onFinal?.(segment);
    }

    setProvisional(text: string): void {
        this.provisional = text;
        this.emit();
    }

    clear(): void {
        this.segments = [];
        this.provisional = "";
        this.emit();
    }

    allText(): string {
        return this.segments.map((s) => s.text).join("\n");
    }
}

export class StreamPreviewView extends ItemView {
    private store: StreamStore;
    private listEl!: HTMLDivElement;
    private provisionalEl!: HTMLDivElement;
    private follow = true;
    private unsubscribe: (() => void) | null = null;

    constructor(leaf: WorkspaceLeaf, store: StreamStore) {
        super(leaf);
        this.store = store;
    }

    getViewType(): string {
        return STREAM_VIEW_TYPE;
    }

    getDisplayText(): string {
        return "VoxCraft 速報";
    }

    getIcon(): string {
        return "captions";
    }

    async onOpen(): Promise<void> {
        const root = this.contentEl;
        root.empty();
        root.addClass("voxcraft-stream-pane");

        const header = root.createDiv({ cls: "voxcraft-stream-head" });
        header.createSpan({ cls: "voxcraft-stream-title", text: "速報（表示専用）" });
        const followBtn = header.createEl("button", { text: "追従中" });
        followBtn.addEventListener("click", () => {
            this.follow = !this.follow;
            followBtn.setText(this.follow ? "追従中" : "追従OFF");
            if (this.follow) this.scrollToBottom();
        });
        const copyBtn = header.createEl("button", { text: "全コピー" });
        copyBtn.addEventListener("click", () => {
            void navigator.clipboard.writeText(this.store.allText());
        });
        const clearBtn = header.createEl("button", { text: "消去" });
        clearBtn.addEventListener("click", () => this.store.clear());

        this.listEl = root.createDiv({ cls: "voxcraft-stream-list" });
        this.provisionalEl = root.createDiv({
            cls: "voxcraft-stream-provisional",
            text: "（速報が届くとここに表示されます）",
        });
        // 手でスクロールし始めたら追従を止める（読み返し中に引き戻さない）。
        this.listEl.addEventListener("scroll", () => {
            const nearBottom =
                this.listEl.scrollHeight - this.listEl.scrollTop - this.listEl.clientHeight < 40;
            if (!nearBottom && this.follow) {
                this.follow = false;
                followBtn.setText("追従OFF");
            }
        });

        this.unsubscribe = this.store.subscribe(() => this.render());
        this.render();
    }

    async onClose(): Promise<void> {
        this.unsubscribe?.();
        this.unsubscribe = null;
    }

    private render(): void {
        if (!this.listEl) return;
        this.listEl.empty();
        for (const seg of this.store.segments) {
            const row = this.listEl.createDiv({ cls: "voxcraft-stream-seg" });
            row.createSpan({ cls: "voxcraft-stream-time", text: seg.timeLabel });
            const body = row.createSpan({ cls: "voxcraft-stream-text" });
            body.setText(seg.text);
            if (seg.translation) {
                row.createDiv({ cls: "voxcraft-stream-translation", text: seg.translation });
            }
            const copy = row.createEl("button", { text: "コピー", cls: "voxcraft-stream-copy" });
            copy.addEventListener("click", () => {
                void navigator.clipboard.writeText(seg.text);
            });
        }
        if (this.store.provisional) {
            this.provisionalEl.setText(this.store.provisional);
            this.provisionalEl.addClass("is-active");
        } else {
            this.provisionalEl.setText("（速報が届くとここに表示されます）");
            this.provisionalEl.removeClass("is-active");
        }
        if (this.follow) this.scrollToBottom();
    }

    private scrollToBottom(): void {
        this.listEl.scrollTop = this.listEl.scrollHeight;
    }
}
