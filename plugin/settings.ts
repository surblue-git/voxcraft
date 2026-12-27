import { App, Notice, Platform, PluginSettingTab, Setting } from "obsidian";
import type VoxCraftPlugin from "./main";
import { AudioInputDevice, listAudioInputs } from "./audio";
import { DictModal, fetchAudioDevices, fetchDictionaryCatalog, fetchHealth, httpBase } from "./dict";
import type { TranscribeLanguage } from "./ws";

export interface VoxEndpoint {
    label: string; // 表示名（例:「自宅LAN」「Tailscale」）
    url: string;   // ws://host:port/ws
}

export const AUTO = "auto"; // selection が "auto" なら候補すべてへ同時接続し、繋がった方を採用

export interface VoxCraftSettings {
    endpoints: VoxEndpoint[]; // 接続先候補（上から順に試すが、自動時は同時接続レース）
    selection: string;        // "auto" | エンドポイントの url（固定接続）
    dictionarySetByEndpoint: Record<string, string>; // 接続先URLごとの辞書セットID
    systemDeviceByEndpoint: Record<string, string>;  // 接続先URLごとのPC音声の入力先（空=既定の出力）
    transcribeLanguage: TranscribeLanguage; // 文字起こしの言語。口述には効かない
    transcribeLowLatency: boolean;
    offlineMode: boolean; // 完全オフライン。再変換(Google CGI)を使わない
    localServerDir: string; // このPCのサーバーフォルダ（control.ps1 がある場所）
    nemotronModelDir: string; // Nemotron モデルフォルダの絶対パス（空=未使用）
    localWhisperModel: string; // プラグイン起動時に渡すWhisperモデル（空=サーバー側既定）
    streamPreview: boolean; // プラグイン起動時に速報プレビューを有効にするか
    transcribeFolder: string;
    stripJaAlnumSpace: boolean; // 日本語と英数字の間の半角スペース除去
    symbolDictation: boolean;   // 「まる」等の記号読み上げ
    enableCommands: boolean;    // 音声コマンドを有効化
    commandFuzzy: boolean;      // 表記が外れても読みが合えばコマンドとして扱う
    commandPrefix: string;      // 空なら常時判定、非空なら「この語で始まる発話」のみ
    autoReconvertLast: boolean; // 「変換戻し」時、直前チャンクを対象にする
    insertAt: "anchor" | "cursor"; // 口述の挿入位置。anchor=固定アンカー（既定）/ cursor=カーソル追従
    pauseComma: boolean;        // 短い息継ぎでチャンクが切れたら「、」で接続する
    showToolbar: boolean;       // 口述中に画面下部の操作ツールバーを表示する
    suppressKeyboard: boolean;  // 口述中はソフトキーボードを出さない（モバイルのみ）
    keepScreenOn: boolean;      // 文字起こし中は画面を消さない（モバイルのみ）
    serverUrl?: string;         // 後方互換: 旧・単一URL（読み込み時に endpoints へ移行）
}

export const DEFAULT_SETTINGS: VoxCraftSettings = {
    endpoints: [{ label: "このPC", url: "ws://localhost:8760/ws" }],
    selection: AUTO,
    dictionarySetByEndpoint: {},
    systemDeviceByEndpoint: {},
    // 既定は自動判別。純日本語の録音で誤って英語と判定した実測は 0.4〜0.8% で、
    // しかも全部が1.6秒未満の短いチャンク（サーバー側で判定から外している）。
    // 選ばせるほど当たらない設定なので、既定で正しく動くほうを選ぶ。
    transcribeLanguage: "auto",
    transcribeLowLatency: true,
    offlineMode: false,
    localServerDir: "",
    nemotronModelDir: "",
    localWhisperModel: "",
    streamPreview: true,
    transcribeFolder: "音声メモ",
    stripJaAlnumSpace: true,
    symbolDictation: true,
    enableCommands: true,
    commandFuzzy: true,
    commandPrefix: "",
    autoReconvertLast: true,
    insertAt: "anchor",
    pauseComma: true,
    showToolbar: true,
    suppressKeyboard: true,
    keepScreenOn: true,
};

// 旧バージョン（単一 serverUrl）の設定を新モデルへ移行する。
export function migrateSettings(s: VoxCraftSettings): VoxCraftSettings {
    if ((!s.endpoints || s.endpoints.length === 0) && s.serverUrl) {
        s.endpoints = [{ label: "サーバー", url: s.serverUrl }];
    }
    if (!s.endpoints || s.endpoints.length === 0) {
        s.endpoints = [...DEFAULT_SETTINGS.endpoints];
    }
    if (!s.selection) s.selection = AUTO;
    if (!s.dictionarySetByEndpoint || typeof s.dictionarySetByEndpoint !== "object") {
        s.dictionarySetByEndpoint = {};
    }
    if (!s.systemDeviceByEndpoint || typeof s.systemDeviceByEndpoint !== "object") {
        s.systemDeviceByEndpoint = {};
    }
    if (s.insertAt !== "cursor") s.insertAt = "anchor";
    if (typeof s.pauseComma !== "boolean") s.pauseComma = true;
    if (typeof s.showToolbar !== "boolean") s.showToolbar = true;
    if (typeof s.suppressKeyboard !== "boolean") s.suppressKeyboard = true;
    if (typeof s.keepScreenOn !== "boolean") s.keepScreenOn = true;
    if (typeof s.transcribeLowLatency !== "boolean") s.transcribeLowLatency = true;
    if (typeof s.transcribeFolder !== "string") s.transcribeFolder = "音声メモ";
    delete s.serverUrl;
    return s;
}

// 実際に接続を試みる URL 一覧を返す（selection に従う）。
export function resolveUrls(s: VoxCraftSettings): string[] {
    const all = s.endpoints.map((e) => e.url.trim()).filter(Boolean);
    if (s.selection === AUTO || !s.selection) return all;
    return all.includes(s.selection) ? [s.selection] : all;
}

// ---- PC音声（この端末）の入力デバイス ----
//
// 端末ごとに違うものなので、Vault の data.json には入れない。同期で他機へ渡ると
// 存在しない deviceId を指すことになり、録音が始まらない（あるいは別の機械の
// デバイス名が表示される）。localStorage は Vault 単位かつ端末ローカル。
const SYSTEM_INPUT_KEY = "voxcraft:system-input";

export function loadSystemInput(app: App): AudioInputDevice | null {
    const raw = app.loadLocalStorage(SYSTEM_INPUT_KEY);
    if (!raw || typeof raw !== "object") return null;
    const { deviceId, label } = raw as Partial<AudioInputDevice>;
    if (typeof deviceId !== "string" || !deviceId) return null;
    return { deviceId, label: typeof label === "string" ? label : "" };
}

export function saveSystemInput(app: App, choice: AudioInputDevice | null): void {
    app.saveLocalStorage(SYSTEM_INPUT_KEY, choice);
}

// URL に対応する表示名（見つからなければ URL そのもの）。
export function labelForUrl(s: VoxCraftSettings, url: string): string {
    const ep = s.endpoints.find((e) => e.url.trim() === url);
    return ep ? ep.label : url;
}

export class VoxCraftSettingTab extends PluginSettingTab {
    plugin: VoxCraftPlugin;

    constructor(app: App, plugin: VoxCraftPlugin) {
        super(app, plugin);
        this.plugin = plugin;
    }

    // コマンド「PC音声の文字起こし」で、サーバー機のどこから音を取るか。
    // 既定は Windows の「既定の出力」のループバックだが、既定がモニターのまま
    // ヘッドホンで聴いている、といった食い違いだと無音を録り続けることになる。
    // 一覧はサーバー機のものなので、Android から設定しても同じように効く。
    private displayServerSystemInput(containerEl: HTMLElement): void {
        containerEl.createEl("h3", { text: "PC音声（サーバー機）" });
        containerEl.createEl("p", {
            text:
                "コマンド「PC音声の文字起こし【サーバー機】」で使う、サーバー機側の入力先。" +
                "「既定の出力」のままにしておくと、Windowsの出力先の切り替えに追従する" +
                "（ヘッドホンを繋いだらそちら、外したらスピーカー）。" +
                "［ループバック］は再生音をそのまま取る（何も鳴っていなければ無音）。" +
                "接続先ごとに保存される。",
            cls: "setting-item-description",
        });

        for (const endpoint of this.plugin.settings.endpoints) {
            const url = endpoint.url.trim();
            if (!url) continue;
            const saved = this.plugin.systemDeviceFor(url);
            const setting = new Setting(containerEl)
                .setName(`入力先 — ${endpoint.label || url}`)
                .setDesc("サーバーからデバイス一覧を読み込み中…");
            setting.addDropdown((d) => {
                d.addOption("", "読み込み中…");
                d.selectEl.disabled = true;
                void fetchAudioDevices(url)
                    .then(({ devices, error }) => {
                        d.selectEl.empty();
                        const fallback = devices.find((x) => x.isDefault);
                        d.addOption(
                            "",
                            fallback
                                ? `既定の出力（今は ${fallback.name}）`
                                : "既定の出力"
                        );
                        for (const dev of devices) {
                            const kind = dev.kind === "loopback" ? "再生音" : "入力";
                            d.addOption(dev.name, `［${kind}］${dev.name}`);
                        }
                        // 保存済みが消えていても黙って既定へ戻さない。ここで戻すと
                        // 「設定を開いただけで選択が変わっていた」ことに気づけない。
                        if (saved && !devices.some((x) => x.name === saved)) {
                            d.addOption(saved, `${saved}（見つかりません）`);
                        }
                        d.setValue(saved);
                        d.selectEl.disabled = false;
                        setting.setDesc(
                            error
                                ? `⚠ ${error}`
                                : devices.length === 0
                                    ? "取り込める入力先がありません（Windows以外のサーバー機など）。"
                                    : "録音中の変更は次回から適用される。"
                        );
                        d.onChange(async (v) => {
                            await this.plugin.setSystemDeviceFor(url, v);
                        });
                    })
                    .catch((error) => {
                        d.selectEl.disabled = true;
                        setting.setDesc(
                            `デバイス一覧を取得できません: ${error instanceof Error ? error.message : error}`
                        );
                    });
            });
        }
    }

    // PC音声を「この端末で取って送る」ための入力デバイス選択。
    // Windows のステレオミキサー（既定では無効なので mmsys.cpl で有効化が要る）や
    // 仮想オーディオケーブルを選ぶと、再生音が普通の録音デバイスとして取れる。
    private displaySystemInput(containerEl: HTMLElement): void {
        containerEl.createEl("h3", { text: "PC音声（この端末）" });
        containerEl.createEl("p", {
            text:
                "コマンド「PC音声の文字起こし【この端末】」で使う入力デバイス。" +
                "Windowsの「ステレオ ミキサー」（Win+R → mmsys.cpl → 録音タブ → " +
                "右クリックで「無効なデバイスの表示」→ 有効化）を選ぶと、この端末の" +
                "再生音をそのまま認識サーバーへ送れる。" +
                "サーバー機が別のPCでも、辞書と録音をサーバー側に一本化したまま使える。",
            cls: "setting-item-description",
        });
        containerEl.createEl("p", {
            text:
                "この設定は端末ごとに保存される（Vaultの設定同期には乗らない）。" +
                "デバイス名の一覧を出すためにマイクの許可を一度求めることがある。",
            cls: "setting-item-description",
        });

        const saved = loadSystemInput(this.app);
        new Setting(containerEl)
            .setName("入力デバイス")
            .setDesc("未設定のままだと、このコマンドは開始せずに設定を促す。")
            .addDropdown((d) => {
                const fill = (devices: AudioInputDevice[]) => {
                    d.selectEl.empty();
                    d.addOption("", "（未設定）");
                    for (const dev of devices) d.addOption(dev.deviceId, dev.label);
                    // 保存済みが一覧に無くても選択肢としては残す。ここで黙って
                    // 「未設定」に戻すと、設定を開いただけで選択が消える。
                    if (saved && !devices.some((x) => x.deviceId === saved.deviceId)) {
                        d.addOption(
                            saved.deviceId,
                            `${saved.label || saved.deviceId}（見つかりません）`
                        );
                    }
                    d.setValue(saved?.deviceId ?? "");
                };
                fill([]);
                d.onChange((v) => {
                    if (!v) {
                        saveSystemInput(this.app, null);
                        return;
                    }
                    const label = d.selectEl.selectedOptions[0]?.text ?? "";
                    saveSystemInput(this.app, { deviceId: v, label });
                });
                void listAudioInputs()
                    .then(fill)
                    .catch(() => {
                        new Notice("VoxCraft: 入力デバイスの一覧を取得できませんでした。");
                    });
            });
    }

    display(): void {
        const { containerEl } = this;
        containerEl.empty();
        containerEl.createEl("h2", { text: "VoxCraft 音声入力" });

        // ---- 接続先の選択 ----
        containerEl.createEl("h3", { text: "接続先" });

        new Setting(containerEl)
            .setName("接続先の選択")
            .setDesc(
                "「自動」なら、録音開始時に下の候補すべてへ同時接続し、最初に繋がった方を使う。" +
                "自宅ではLAN、外出先ではTailscaleが自動的に選ばれる。特定の候補に固定することもできる。" +
                "マイクのリボンアイコンを右クリック（長押し）、またはコマンド「接続先を選択」からもここを切り替えられる。"
            )
            .addDropdown((d) => {
                d.addOption(AUTO, "自動（つながる方）");
                for (const ep of this.plugin.settings.endpoints) {
                    if (ep.url.trim()) d.addOption(ep.url.trim(), `${ep.label}`);
                }
                d.setValue(this.plugin.settings.selection);
                d.onChange(async (v) => {
                    this.plugin.settings.selection = v;
                    await this.plugin.saveSettings();
                });
            });

        new Setting(containerEl)
            .setName("完全オフラインで文字起こし")
            .setDesc(
                "自宅サーバーへ接続せず、このPC（localhost）の認識サーバーだけで完結させます。" +
                "再変換（Google CGI）は使えなくなります（読みだけの候補になります）。" +
                "外出先や通信不良の会場で、未公開の取材音声を外に出さないための設定です。" +
                "サーバー側でも VOXCRAFT_OFFLINE=1 と VOXCRAFT_STREAM_PREVIEW=1 を併せて設定してください。"
            )
            .addToggle((t) => t.setValue(this.plugin.settings.offlineMode).onChange(async (v) => {
                this.plugin.settings.offlineMode = v;
                await this.plugin.saveSettings();
            }));

        // ---- ローカルサーバーの起動・停止（デスクトップのみ） ----
        containerEl.createEl("h3", { text: "ローカルサーバー（このPCで起動）" });
        containerEl.createEl("p", {
            text:
                "サーバーを手動で起動する代わりに、プラグインから server/control.ps1 を呼んで起動・停止できます。" +
                "サーバーフォルダには Python 3.12 の .venv が必要です（autostart.cmd がそれを使います）。" +
                "起動時にここで指定した環境変数（オフライン/速報プレビュー/モデル）が渡ります。" +
                "録音中は停止できません。",
            cls: "setting-item-description",
        });
        new Setting(containerEl)
            .setName("サーバーフォルダ")
            .setDesc("server フォルダの絶対パス（control.ps1 がある場所）。例: C:\\Users\\you\\voxcraft\\server")
            .addText((t) => {
                t.inputEl.setAttribute("aria-label", "サーバーフォルダの絶対パス");
                t.setPlaceholder("C:\\...\\voxcraft\\server")
                    .setValue(this.plugin.settings.localServerDir)
                    .onChange(async (v) => {
                        this.plugin.settings.localServerDir = v.trim();
                        await this.plugin.saveSettings();
                    });
            });
        new Setting(containerEl)
            .setName("Nemotron モデルフォルダ")
            .setDesc("encoder.int8.onnx 等があるフォルダの絶対パス。補正を Nemotron にする場合（VOXCRAFT_REFINER=nemotron）はサーバー側の環境変数も必要です。")
            .addText((t) => {
                t.inputEl.setAttribute("aria-label", "Nemotron モデルフォルダの絶対パス");
                t.setPlaceholder("C:\\...\\dena-ja-dialogue-560ms-int8")
                    .setValue(this.plugin.settings.nemotronModelDir)
                    .onChange(async (v) => {
                        this.plugin.settings.nemotronModelDir = v.trim();
                        await this.plugin.saveSettings();
                    });
            });
        new Setting(containerEl)
            .setName("Whisper モデル（起動時）")
            .setDesc("空ならサーバー側の既定。このPC運用では small 推奨（口述・補正の両方に small が入ります）。")
            .addText((t) => {
                t.inputEl.setAttribute("aria-label", "Whisper モデル名");
                t.setPlaceholder("small")
                    .setValue(this.plugin.settings.localWhisperModel)
                    .onChange(async (v) => {
                        this.plugin.settings.localWhisperModel = v.trim();
                        await this.plugin.saveSettings();
                    });
            });
        new Setting(containerEl)
            .setName("速報プレビューを有効にして起動")
            .setDesc("プラグインから起動するときに VOXCRAFT_STREAM_PREVIEW=1 を渡します。")
            .addToggle((t) => t.setValue(this.plugin.settings.streamPreview).onChange(async (v) => {
                this.plugin.settings.streamPreview = v;
                await this.plugin.saveSettings();
            }));
        new Setting(containerEl)
            .setName("ローカルサーバー")
            .setDesc("control.ps1 を実行します。起動はモデルのロード完了まで数十秒かかる場合があります。")
            .addButton((b) => b.setButtonText("起動").onClick(() => void this.plugin.controlLocalServer("start")))
            .addButton((b) => b.setButtonText("再起動").onClick(() => void this.plugin.controlLocalServer("restart")))
            .addButton((b) => b.setButtonText("停止").setWarning().onClick(() => void this.plugin.controlLocalServer("stop")));

        // ---- エンドポイント一覧の編集 ----
        containerEl.createEl("h3", { text: "接続先の候補（エンドポイント）" });
        containerEl.createEl("p", {
            text:
                "認識サーバー（自宅PC）のアドレスを候補として登録する。" +
                "例: 自宅LAN = ws://192.168.x.x:8760/ws、Tailscale = ws://100.x.x.x:8760/ws、" +
                "このPC自身 = ws://localhost:8760/ws。",
            cls: "setting-item-description",
        });

        this.plugin.settings.endpoints.forEach((ep, i) => {
            const setting = new Setting(containerEl)
                .setName(`候補 ${i + 1}`)
                .addText((t) =>
                    t
                        .setPlaceholder("表示名（例: 自宅LAN）")
                        .setValue(ep.label)
                        .onChange(async (v) => {
                            ep.label = v;
                            await this.plugin.saveSettings();
                        })
                )
                .addText((t) => {
                    t.setPlaceholder("ws://host:8760/ws")
                        .setValue(ep.url)
                        .onChange(async (v) => {
                            const prev = ep.url.trim();
                            ep.url = v;
                            // 固定選択していた URL を編集したら selection も追従。
                            if (this.plugin.settings.selection === prev) {
                                this.plugin.settings.selection = v.trim();
                            }
                            if (prev && prev !== v.trim()) {
                                if (this.plugin.settings.dictionarySetByEndpoint[prev]) {
                                    this.plugin.settings.dictionarySetByEndpoint[v.trim()] =
                                        this.plugin.settings.dictionarySetByEndpoint[prev];
                                    delete this.plugin.settings.dictionarySetByEndpoint[prev];
                                }
                                if (this.plugin.settings.systemDeviceByEndpoint[prev]) {
                                    this.plugin.settings.systemDeviceByEndpoint[v.trim()] =
                                        this.plugin.settings.systemDeviceByEndpoint[prev];
                                    delete this.plugin.settings.systemDeviceByEndpoint[prev];
                                }
                            }
                            await this.plugin.saveSettings();
                        });
                    t.inputEl.style.minWidth = "22em";
                })
                .addExtraButton((b) =>
                    b
                        .setIcon("trash")
                        .setTooltip("この候補を削除")
                        .onClick(async () => {
                            const removed = this.plugin.settings.endpoints[i].url.trim();
                            this.plugin.settings.endpoints.splice(i, 1);
                            if (this.plugin.settings.selection === removed) {
                                this.plugin.settings.selection = AUTO;
                            }
                            delete this.plugin.settings.dictionarySetByEndpoint[removed];
                            delete this.plugin.settings.systemDeviceByEndpoint[removed];
                            await this.plugin.saveSettings();
                            this.display();
                        })
                );
            setting.controlEl.style.flexWrap = "wrap";
        });

        new Setting(containerEl).addButton((b) =>
            b
                .setButtonText("＋ 候補を追加")
                .onClick(async () => {
                    this.plugin.settings.endpoints.push({ label: "", url: "" });
                    await this.plugin.saveSettings();
                    this.display();
                })
        );

        // ---- PC音声の入力先 ----
        // サーバー機側はモバイルからでも設定できる（音を取るのは向こうなので）。
        this.displayServerSystemInput(containerEl);
        if (!Platform.isMobile) this.displaySystemInput(containerEl);

        // ---- サーバーの状態確認 ----
        containerEl.createEl("h3", { text: "サーバーの状態" });

        const statusEl = containerEl.createEl("p", {
            text: "「接続確認」を押すとサーバーの稼働状況を表示します。",
            cls: "setting-item-description",
        });

        new Setting(containerEl)
            .setName("接続確認")
            .setDesc("選択中の接続先に問い合わせて、モデル・デバイス・設定を表示する。")
            .addButton((b) =>
                b.setButtonText("接続確認").onClick(async () => {
                    const urls = resolveUrls(this.plugin.settings);
                    if (urls.length === 0) {
                        statusEl.setText("接続先が設定されていません。");
                        return;
                    }
                    statusEl.setText("確認中…");
                    const lines: string[] = [];
                    let failed = false;
                    for (const url of urls) {
                        try {
                            const h = await fetchHealth(url);
                            const punct = h.autoPunctuation ? "自動句読点ON" : "自動句読点OFF";
                            lines.push(
                                `✅ ${labelForUrl(this.plugin.settings, url)} (${httpBase(url)}) — ` +
                                `${h.resolvedModel ?? h.model} / ${h.device}・${h.compute} / ` +
                                `beam=${h.beamSize ?? "?"} / ${punct}` +
                                (h.dictError ? ` / ⚠ 辞書エラー: ${h.dictError}` : "")
                            );
                        } catch (e) {
                            failed = true;
                            lines.push(
                                `❌ ${labelForUrl(this.plugin.settings, url)} (${httpBase(url)}) — ` +
                                `応答なし（${e instanceof Error ? e.message : e}）`
                            );
                        }
                    }
                    if (failed) {
                        lines.push(
                            "→ 自宅PCで server/start-server.bat をダブルクリックして起動してください " +
                            "（または server で .\\control.ps1 start）。外出先でも落ちないよう常駐させる場合は " +
                            ".\\install-supervisor.ps1 で監視を登録。"
                        );
                    }
                    statusEl.setText(lines.join("\n"));
                    statusEl.style.whiteSpace = "pre-wrap";
                })
            );

        // ---- ユーザー辞書 ----
        containerEl.createEl("h3", { text: "ユーザー辞書" });
        containerEl.createEl("p", {
            text:
                "誤変換を望む表記に置き換える。現在はサーバー上の共通辞書をここから編集でき、" +
                "保存すると再起動なしで反映される（Androidからも編集可）。",
            cls: "setting-item-description",
        });

        containerEl.createEl("p", {
            text: "辞書セットは接続先ごとに保存され、録音・再変換・音声からの復旧へ共通して適用されます。",
            cls: "setting-item-description",
        });
        for (const endpoint of this.plugin.settings.endpoints) {
            const url = endpoint.url.trim();
            if (!url) continue;
            const setting = new Setting(containerEl)
                .setName(`使用する辞書 — ${endpoint.label || url}`)
                .setDesc("サーバーから辞書一覧を読み込み中…");
            setting.addDropdown((dropdown) => {
                dropdown.addOption("", "読み込み中…");
                dropdown.setValue("");
                dropdown.selectEl.disabled = true;
                void fetchDictionaryCatalog(url).then((catalog) => {
                    const sets = catalog.sets.filter((item) => item.valid);
                    dropdown.selectEl.empty();
                    for (const item of sets) dropdown.addOption(item.id, item.name);
                    const selected = this.plugin.dictionarySetIdFor(url);
                    dropdown.setValue(sets.some((item) => item.id === selected) ? selected : sets[0]?.id ?? "");
                    dropdown.selectEl.disabled = sets.length === 0;
                    const chosen = sets.find((item) => item.id === dropdown.getValue());
                    setting.setDesc(chosen
                        ? `${chosen.description || chosen.name} / 構成: ${chosen.profiles.join(" + ")} / 登録先: ${chosen.writableProfile || chosen.profiles[chosen.profiles.length - 1]}`
                        : "利用できる辞書セットがありません。");
                    dropdown.onChange(async (setId) => {
                        await this.plugin.setDictionarySetFor(url, setId);
                        this.display();
                    });
                }).catch((error) => {
                    dropdown.selectEl.disabled = true;
                    setting.setDesc(`辞書一覧を取得できません: ${error instanceof Error ? error.message : error}`);
                });
            });
        }

        new Setting(containerEl)
            .setName("辞書を編集")
            .setDesc("置換（replacements）と記号語（symbols）の一覧を開く。")
            .addButton((b) =>
                b.setButtonText("辞書を開く").onClick(() => {
                    const urls = resolveUrls(this.plugin.settings);
                    const url = this.plugin.activeUrl() ?? urls[0];
                    if (!url) {
                        new Notice("VoxCraft: 接続先が設定されていません");
                        return;
                    }
                    new DictModal(this.app, url).open();
                })
            );

        // ---- 認識・整形オプション ----
        containerEl.createEl("h3", { text: "認識・整形" });

        new Setting(containerEl)
            .setName("文字起こしは速報を優先")
            .setDesc("短い区間で先に表示し、約30秒分の文脈で順次補正します。速報には誤認識が増える場合があります。オフにすると従来の長い区間で認識します。次回の開始から適用。")
            .addToggle((t) => t.setValue(this.plugin.settings.transcribeLowLatency).onChange(async (v) => {
                this.plugin.settings.transcribeLowLatency = v;
                await this.plugin.saveSettings();
            }));

        new Setting(containerEl)
            .setName("音声メモの保存フォルダ")
            .setDesc("Vault内のフォルダ。開始時に日時名の専用ノートを作成します。未作成のフォルダは自動作成。空欄はVault直下。手動メモは別ノートに記入してください。")
            .addText((t) => {
                t.inputEl.setAttribute("aria-label", "音声メモの保存フォルダ");
                t.setPlaceholder("音声メモ").setValue(this.plugin.settings.transcribeFolder).onChange(async (v) => {
                    this.plugin.settings.transcribeFolder = v.trim();
                    await this.plugin.saveSettings();
                });
            });

        new Setting(containerEl)
            .setName("文字起こしの言語")
            .setDesc(
                "口述には影響しない（常に日本語）。" +
                "既定の「自動判別」は、チャンクごとに言語を判定して切り替える。" +
                "純日本語の録音で誤って英語と判定したのは実測 0.4〜0.8%（全部1.6秒未満の短いチャンクで、" +
                "それらは判定から外してある）。代償は1チャンクあたり約96ミリ秒。" +
                "固定したいときだけ日本語／英語を選ぶ。英語では日本語向けの後処理（辞書・自動句読点）が当たらない。"
            )
            .addDropdown((d) => {
                d.addOption("auto", "自動判別（既定）");
                d.addOption("ja", "日本語に固定");
                d.addOption("en", "英語に固定");
                d.setValue(this.plugin.settings.transcribeLanguage);
                d.onChange(async (v) => {
                    this.plugin.settings.transcribeLanguage = v as TranscribeLanguage;
                    await this.plugin.saveSettings();
                });
            });

        new Setting(containerEl)
            .setName("英数字まわりの半角スペースを除去")
            .setDesc("日本語と英数字の間に勝手に入る半角スペースを取り除く。")
            .addToggle((t) =>
                t.setValue(this.plugin.settings.stripJaAlnumSpace).onChange(async (v) => {
                    this.plugin.settings.stripJaAlnumSpace = v;
                    await this.plugin.saveSettings();
                })
            );

        new Setting(containerEl)
            .setName("息継ぎで読点を打つ")
            .setDesc(
                "短い息継ぎ（2秒以内）で文が切れたとき、続きを「、」でつないで挿入する。" +
                "読点の位置は話すときの間がそのまま反映される。長い沈黙（考え中）には打たない。" +
                "文字起こしモードでは無効。"
            )
            .addToggle((t) =>
                t.setValue(this.plugin.settings.pauseComma).onChange(async (v) => {
                    this.plugin.settings.pauseComma = v;
                    await this.plugin.saveSettings();
                })
            );

        new Setting(containerEl)
            .setName("記号の読み上げ変換")
            .setDesc("「まる」→。、「てん」→、、「かいぎょう」→改行 などを変換する。")
            .addToggle((t) =>
                t.setValue(this.plugin.settings.symbolDictation).onChange(async (v) => {
                    this.plugin.settings.symbolDictation = v;
                    await this.plugin.saveSettings();
                })
            );

        new Setting(containerEl)
            .setName("挿入位置をカーソルに追従")
            .setDesc(
                "OFF（既定）: 録音開始時に立てた固定アンカーへ追記し続ける（カーソル移動や背面作業の影響を受けない）。" +
                "ON: 口述中にカーソルを動かすと、次の発話からその位置に挿入される（誤タップで挿入位置が飛ぶ点に注意）。" +
                "文字起こしモードは常にアンカー固定。"
            )
            .addToggle((t) =>
                t.setValue(this.plugin.settings.insertAt === "cursor").onChange(async (v) => {
                    this.plugin.settings.insertAt = v ? "cursor" : "anchor";
                    await this.plugin.saveSettings();
                })
            );

        new Setting(containerEl)
            .setName("録音中に操作ツールバーを表示")
            .setDesc(
                "音声入力（口述）中、画面下部にマイク・入力キャンセル・入力復元・句読点・辞書などの" +
                "ボタンを表示する。モバイルで特に便利。文字起こしモードでは表示しない。"
            )
            .addToggle((t) =>
                t.setValue(this.plugin.settings.showToolbar).onChange(async (v) => {
                    this.plugin.settings.showToolbar = v;
                    await this.plugin.saveSettings();
                })
            );

        if (Platform.isMobile) {
            new Setting(containerEl)
                .setName("録音中はキーボードを出さない")
                .setDesc(
                    "口述中は画面を触ってもソフトキーボードが出ないようにする（ツールバーが隠れないため）。" +
                    "カーソル移動や範囲選択はそのままできる。入力したいときはツールバーの⌨ボタンで出す。"
                )
                .addToggle((t) =>
                    t.setValue(this.plugin.settings.suppressKeyboard).onChange(async (v) => {
                        this.plugin.settings.suppressKeyboard = v;
                        await this.plugin.saveSettings();
                        this.plugin.refreshKeyboardSuppression();
                    })
                );

            new Setting(containerEl)
                .setName("文字起こし中は画面を消さない")
                .setDesc(
                    "文字起こしの録音中、放置による画面の自動消灯を抑える（Android は画面が消えると録音が止まるため）。" +
                    "電源ボタンを押した場合や他アプリに切り替えた場合は OS が解除するので、そこでは止まる。" +
                    "口述（通常の音声入力）には掛からない。"
                )
                .addToggle((t) =>
                    t.setValue(this.plugin.settings.keepScreenOn).onChange(async (v) => {
                        this.plugin.settings.keepScreenOn = v;
                        await this.plugin.saveSettings();
                    })
                );
        }

        new Setting(containerEl)
            .setName("音声コマンドを有効化")
            .setDesc(
                "「入力キャンセル」「入力復元」「変換戻し」「AをBに修正」「Aを再変換」「ここを言い直し」「入力終了」等を認識する。"
            )
            .addToggle((t) =>
                t.setValue(this.plugin.settings.enableCommands).onChange(async (v) => {
                    this.plugin.settings.enableCommands = v;
                    await this.plugin.saveSettings();
                })
            );

        new Setting(containerEl)
            .setName("読みでコマンドを拾う")
            .setDesc(
                "表記が違っても音が合っていればコマンドとして扱う" +
                "（例:「にゅりょくキャンセル」→「入力キャンセル」）。" +
                "判断が微妙なものは本文に入れたうえで、実行ボタン付きの通知を出す。"
            )
            .addToggle((t) =>
                t.setValue(this.plugin.settings.commandFuzzy).onChange(async (v) => {
                    this.plugin.settings.commandFuzzy = v;
                    await this.plugin.saveSettings();
                })
            );

        new Setting(containerEl)
            .setName("コマンドのプレフィックス語")
            .setDesc(
                "誤爆を防ぐため、この語で始まる発話だけをコマンドとして扱う（例:「コマンド」）。" +
                "空欄なら発話全体がコマンド文のときに判定。"
            )
            .addText((t) =>
                t
                    .setPlaceholder("（空欄可）")
                    .setValue(this.plugin.settings.commandPrefix)
                    .onChange(async (v) => {
                        this.plugin.settings.commandPrefix = v.trim();
                        await this.plugin.saveSettings();
                    })
            );
    }
}
