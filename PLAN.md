# PLAN.md — BRIM v2.0 実装計画

- 対応設計書: `docs/BRIM_RNA_ATAC_Integration_Design_v2.md`（版2.0, 2026-09-04）
- 現在Phase: **Phase 7 GSE157359実データ検証の事前確認**
- 最終更新: 2026-12-10

## Current development status

この節を、PCやCodexを切り替えて作業を再開するときの唯一の現在地とする。
実装前に`AGENTS.md`、この節、関連する`ARCHITECTURE.md`と設計書を確認すること。

- **2026-12-07 partial比較の性能修正:** `summarize_integration_by_gene` で `DataFrame.copy()` が `attrs`（RNA表全体）を遺伝子ごとに深くコピーしていたため低速だった。attrsを外した浅いビュー上で処理し、RNAのみ遺伝子の行追加（`loc`拡張）もリスト蓄積＋1回concatへ変更。旧実装との差分試験（ランダム150＋監査300件、dtype込み）は差0。合成規模で約1.4〜2倍、規模拡大時の増え方は改善したが完全な線形ではない。実規模の合成ベンチ（RNA 43,000遺伝子・mapped 32,000・edge 12万）で `summarize_integration_by_gene` 1回 約83秒（以前の実データpartialは1800秒超で打切り）。実データそのものでのpartial再実行は未実施。全テスト578 passed。
- **2026-12-08 バグ探しの記録:** 壊れた入力の投入とブラウザ実操作で次を修正。(1) ヘッダーより列が多いデータ行で遺伝子列が検体化する、(2) int64超の巨大値のあふれ、(3) サンプルデータ読込後に群が全てG1へ上書きされる、(4) 遺伝子名・検体名の前後空白、(5) 論理値セルの通過、(6) サンプルの重複合算が検証欄に出ない、(7) ヘッダーのみのDAR表を正常扱い。タブ名の言語不統一も修正。全テスト586 passed。注: 修正途中の全体実行で一度だけ28 failed/8 errorsが出たが、同一コードの再実行（-x付きと通常の2回）では全件通過し、原因は未特定（実行環境起因の可能性。再現せず）。画面からのファイルアップロード操作と、解析実行からZIP出力までの画面通しは未確認。
- **2026-12-08 閾値の統一（ユーザー決定）:** 有意性は全域で「padj < 閾値 かつ |log2FC| >= 閾値」。以前はRNA画面が厳密不等号、統合・ATAC・TF・motifが以上/以下で、境界値のみ結果が異なった。変更箇所: RNA画面・火山/MA・Venn・濃縮・Meta等（`>` を `>=`）、brim_atac/brim_multiomics/brim_tf_integration/brim_motif_import（padjの `<=` を `<`）。境界値を前提にした既存テスト（test_multiomics・test_tf_integration・test_motif_import・motif_support）はこの決定に合わせて更新し、境界の新テストを追加。motifツールが報告したpadj状態の語彙（reported_padj_le_alpha）は出力語彙のため未変更。同日の他の変更: ATAC群の初期値をRNAの同名サンプルから設定（一致しなければ空欄）、ZIPに0.3_RNA_Sample_Conditions.csvとATAC/sample_conditions.csvを追加、manifestにdeg_normalization追記。
- **2026-12-08 第3ラウンド（γ・δ・ε 観点の修正）:** (1) ピーク→遺伝子の対応が0件でATAC/統合タブが落ちる問題、(2) 言語切替で入力が消えるウィジェット（キー追加・bar/dotと数値/カテゴリの選択肢を言語非依存化）、(3) 群名を変えるとサンプル割当が消える問題、(4) ピーク対応を更新しても古いuser_mappingが検証レポートに残る問題、(5) 「padj ≦」の表記を「padj <」に統一、(6) ATAC条件がRNA側の同名サンプルと食い違う場合の警告、(7) 空・重複・予約名のATACサンプル見出しを拒否、(8) 図の日本語フォント優先指定、(9) Info タブでの ZIP二重構築を除去（build_analysis_notebook）。性能: merge_peak_gene_evidence 82s→1.2s、summarize_integration_by_gene 153s→1.4s（23万エッジ・4.3万遺伝子）。旧実装とランダム入力で出力完全一致を確認し、tests/test_vectorized_integration.py で固定。全テスト600 passed。未対応: Exportタブの毎回ZIP構築、ATACタブの再実行コスト、統合サブタブのリセット直後TypeError、バッチのみmanifestの対比・閾値欠落、ATAC単独ZIPのinputs.rna=null、i18n_extra.py不在による日本語訳の不足（約269箇所）、CSVのUTF-8 BOM。
- **2026-12-08 第4ラウンド（残項目の修正）:** (1) バッチのみのmanifestにしきい値・正規化を記録、(2) RNAカウントのみ同梱のATAC ZIPでinputs.rnaがnullになる不整合を解消（ATAC側の種の判定はsettings.rna基準に変更）、(3) ATAC操作で統合の前提が変わったら即再描画（統合サブタブの出現遅れ・リセット直後のTypeErrorを解消）、(4) 日本語モードで英語のままだったUI文字列238件に日本語を追加（i18n_ja.py、ui()が参照。長い解説文は既存の日本語分岐があるため対象外）。副作用: ボタン名・タブ名が日本語になったため、Analyzeボタンにkey=deg_analyze_btnを付与しテストをキー指定へ変更。全テスト607 passed想定（初回は4 failed→上記で解消）。未対応: Exportタブの毎回ZIP構築（既存テストが毎回構築を前提とするため設計変更が必要）、ATAC CSVバイトのキャッシュ、CSVのUTF-8 BOM（チェックサム・既存テストへの影響）、中国語・スペイン語の未訳、画面からの実ファイルアップロード検証（Chrome未接続）。
- **2026-12-08 第5ラウンド（性能・実ブラウザ確認）:** (1) 実データ規模（2万遺伝子・10万ピーク）の再実行1回22秒のうち17秒は、図PNG（plotly+kaleido）を再実行のたびに描き直していたことが原因。内容・形式・解像度をキーに最大24件キャッシュし、2回目以降は約5秒（tests/test_figure_image_cache.py）。ZIP構築は約2秒でキャッシュ不要と判断。(2) アプリ内ブラウザで実ファイルのアップロード→読み込み→検証→群割当→DEG実行→結果表示まで通しで確認（JS DataTransferでinputにファイルを設定）。(3) 日本語メッセージ中のタブ名（Uploadタブ等）を実際のタブ名に統一。Analyzeボタンは説明文が「Analyze」を参照するため英語のまま。CSVのUTF-8 BOMは、ZIP内ファイルのチェックサムと既存テストに影響するため見送り（ExcelはUTF-8指定で開く）。中国語・スペイン語は機械翻訳の品質を検証できないため未実施。【重要】Cドライブの空きが13MBまで枯渇し、全テストで『No space left on device』による失敗が1件発生（608 passed / 1 failed、失敗は環境要因）。第1ラウンドで原因不明とした28 failed/8 errorsも、同様のディスク枯渇だった可能性が高い。
- **2026-12-08 第6ラウンド（ζ数値検算・η操作列ファジング・θ読み戻しの3観点）:** 確認済みバグを修正。(1) LFC閾値0でLFC=0の遺伝子がUp・Down両方に数えられる（RNA側の判定17か所に方向ガードを追加。原因は同日の `>`→`>=` 一括変更）、(2) メタ解析が未検定遺伝子の仮のLFC=0を実測値として扱いmeta_padjを落とす、(3) TPM選択時の相関パネルが遺伝子長を渡さずst.stopで後続タブを遮断、(4) ATACの未検定件数がlfc_is_naを数えない、(5) padjスライダーの刻みで0.05が選べない（刻み0.001へ）、(6) ヒートマップ題名をTop N genes by padjに、(7) 数値のみの遺伝子IDが数値化される（0010→10、1E3→1000.0。converters={0:str}）、(8) エクスポートしたATAC/peak_counts.csvを自分のリーダーが拒否、(9) 注釈時の染色体名変換がmanifestに残らない、(10) グループ名エラーを挟むと古いDEG結果が残る、(11) Single/Multi切替で結果が残りmanifestのフィルタ記録と矛盾、(12) Multiのstudy選択で結果が無効化されない。新テスト9件（修正を外すと失敗することを確認）。全テスト618 passed。未対応: 遺伝子名がNA/null/nanだと『空の遺伝子名』と誤案内、peak_counts.csvとDAR表のpeak_idが染色体変換時に不一致（manifestには記録）、Multi→Single往復で設計が戻らない、TPMで遺伝子長なしのとき後続が停止（仕様）。再発防止案: 有意判定を共通関数へ集約、操作列ファジングのテスト常設、エクスポート読み戻しテスト。
- **2026-12-08 再発防止の3点:** (1) 有意判定を brim_significance.py に集約（RNA側の約30か所を置換。置換で、前回の修正が取りこぼしていたKEGG/GO/STRINGの遺伝子選択7か所のLFC=0ガード欠落も解消。ATAC・統合の規則とランダム4000件で一致を検証、アプリ内に判定の書き直しが残らないことをテストで強制）。(2) 操作列ファジングを tests/test_sequence_fuzz.py に常設（6シード・約3.5分。初版は旧版アプリでも通り検出力ゼロだったため、衝突→改名マクロと先行解析を追加し、旧版で3/6シードが既知バグを検出、修正版は全通過）。限界: RNA側の操作のみでATAC操作は含まない。(3) エクスポート読み戻しテスト tests/test_export_roundtrip.py。これが前回修正の抜け（アプリ自身のCSVは先頭見出しセルが空で、数値のみ遺伝子IDが数値化される）を発見。read_csv_text_index に改め、NA/null/nanという遺伝子名も保持。全テスト638件中637 passed、1件（test_tf_integration_ui）は全体実行中のみ失敗・単独および関連61件の再実行では通過（コミット済み版でも単独52秒かかる重いテストで、負荷による揺れと判断）。
- **2026-12-08 ATAC側の操作列ファジング:** tests/test_atac_sequence_fuzz.py（6シード・約4分）。同梱サンプルでRNA→DAR→注釈（user mapping）→統合を一度通し、ランダム操作後にDAR入力・しきい値・マッピング設定・統合入力の鮮度を検査。検出力は限定的（上流距離のon_change除去という仕込みバグで4シード中1つのみ検出）。全644件通過（全体で26分）。
- **2026-12-08 第7ラウンド（ι不正入力・κエクスポート再現性・λ統計の独立照合）:** 修正: カウントの近整数値の切り捨て→丸め、ATAC columnsモードの染色体NA/空欄→エラー、DARの真偽値拒否、ATACサンプル名のstrip、サンプル名NA/nan/Noneの許容、ATAC読み込みとAnnotateの文字コード・空ファイル・列数不揃いを分かりやすいエラーに、モチーフのCR改行とcsv.Error、分析ログ（単独DEG記録・バッチ再実行で旧行を置換・しきい値を明記・フィルタ変更でログが消える問題）、manifestのフィルタ無効時の値、メタ解析のBH母数を統合遺伝子のみに、batch共変量というヘルプ文の誤り。未修正（設計判断が必要）: ATAC外部size factorの幾何平均1再スケール（最大0.01のずれ）、メタ解析の方向チェックが非有意スタディの符号も使う、RNA-only ORAの背景に全ゼロ遺伝子、「Notebook」が実行可能コードを持たない、manifestにDEGモデルの記述がない、ヘッダーなし遺伝子長ファイルの先頭非数値行、motif短い行のp値欠損の警告、mappingの遺伝子IDの数値化。テスト: test_round7_input_fixes.py, test_round7_log_and_meta.py。
- **2026-12-09 第8ラウンド（π セキュリティ・ο TF/モチーフ・ξ 複数スタディ・μ UI/翻訳）:** 修正: 遺伝子名のHTMLリンク注入とMarkdown/ログ注入（brim_safe_text.py）、BEDヘルパーの空白検査、.streamlit/config.tomlで利用統計を無効化、READMEに外部通信（Google Fonts・MathJax）とCSV数式の注意、Level 3画面が空のLevel 2実行だけでクラッシュ、min_targets超過で紛らわしいエラー（空の結果に）、無関係サンプルの非有限TF活性、複数スタディのVennが交絡した比較を実行・既定選択でクラッシュ、グループ名変更で全サンプルが群1に戻る、重複遺伝子行の合算を件数報告、同じ2群が逆向きのコントラストの警告、requirementsにmatplotlib-venn/upsetplot、日本語UIのタブ名・重複ラベル・zh_TW簡体字・絵文字二重、ユーザー名の$のエスケープ。未修正: CSVの数式注入の既定中和（再読込と整合しないため文書化のみ）、中国語・スペイン語の大半が英語（i18n_extra.py不在、要・人による翻訳確認）、メタ解析のVenn/UpSetがMin contrastsを無視、批判的でないVenn散布ドットの位置、MotifのHOMER p値アンダーフロー時の代表motif、CSVの改行コードがOSで異なりmanifestのハッシュが変わる。
- **2026-12-09 第9ラウンド（σ ドキュメント差・τ ATAC注釈幾何・φ 遺伝子ID・χ 図の中身）:** τの総当たり照合では注釈の幾何（窓・nearest TSS・タイ）は完全一致。修正: 版付きEnsembl IDがRNA側だけ版除去されIntegrationの共有遺伝子が常に0（edge側にも同じ正規化、PAR_Yを保持）、ユーザーmappingの遺伝子名の空白、mygene複数ヒットで最良でなく最後が採用、オンラインIDローダーの空白と非Ensembl記号の誤った切り詰め、デコンボリューション参照の重複遺伝子、ユーザーmapping統合で距離・strand・記号が落ちる、小文字の染色体名（chrx/chrm）、VSTがpydeseq2 0.5で常にlog1pにフォールバックしラベルだけVST（実VSTを実装、失敗時はラベルも正直に）、Vennの領域選択が0件・2群ラベルが空、ヒートマップの色の選択が無効・Coolwarmで例外、GSEAドットの大きさが一定、日本語メッセージ中のタブ名、requirementsの下限（pydeseq2>=0.5、decoupler>=2、streamlit>=1.50）、AGENTS/ARCHITECTURE/README/phase6文書の記述。未修正: 種・ビルド不一致の検査（参照に染色体長がない）、ユーザーmappingの記号とreference gene_idの照合、Excel日付化記号（1-Mar等）の検出、Level 1のsymbol照合が大文字小文字を区別（Level 2は区別しない）、交互作用散布図の軸ラベル（log2FCでなく正規化値の差）、ツールバーDLと画面設定の形式差、QC図がフィルタ後行列、グループ色ピッカーがGene Plotのみ有効、APP_VERSIONが1.1.0のまま。テスト: test_safe_text.py, test_round8_tf_fixes.py, test_round8_multi_fixes.py, test_round9_gene_ids.py, test_round9_figures.py。
- **2026-12-09 第10ラウンド（ρ エラー処理・ω 初心者の誤操作・ψ 移植性）:** 修正: バッチDEGの失敗した比較が画面・ログ・manifest（batch_failed_contrasts）に残らず「完了」と表示、1つのtabの検証エラー（st.stop）で後続のExport/Infoまで空白（TabHalt/tab_guardに置換、st.stopは全廃）、TPMで遺伝子長なし/不一致は停止でなくlog1p(CPM)へ切替（ラベルも追従）、mygene/STRINGの失敗結果が5分キャッシュされ再試行不能（失敗はキャッシュしない）、マッピング率の警告がrerunで消える、KEGG/GO取得の失敗/空で前回の表が別の見出しで残る、TF再実行の失敗で古いメソッドの結果がZIPに残る・MLM→ULM警告がrerunで消える、デコンボリューション(mMCP)の全NaN列（警告して除外）、例外文の1行化（short_error）、カスタム参照アップロードの例外、RNAファイル読込の分かりやすいエラー、Single/Multi切替で入力が半端に残る、遺伝子長ファイルの列選択（count行列を長さとして受理）、全群が1群のとき「Data ready」と表示、Meta tabの文言、アップロード案内の「サイドバー」、n_cpus>61でWindowsがハング（上限61）、CSV出力のLF統一（ZIPのバイトとmanifestのハッシュをOS非依存に）、TFコンセンサスの順序固定、use_container_width→width（36箇所）。未修正: エクスポートの一部だけが失敗した場合の扱い（collect_all_resultsは全体失敗）、古いレベル2結果がZIPから黙って消える、単独Analyze失敗後のanalysis_logの古い行、種/ID方式セレクタ変更が無反応（Load再実行まで反映されない）、Multiのdeg_test_multi選択が固まる（実ブラウザで要確認）、DEG単独実行後にMeta向けの案内、Integrationサブタブが出ない理由が非表示、空のユーザーmappingで「完了」表示、ATAC種の既定がHuman、pickleフィンガープリントの版依存、タイムゾーン表記・日時のオフセット、gene_lengths参照ファイル再生成のCRLF、QC PCAのrandom_state。テスト: test_round10_error_handling.py。
- **2026-12-09 第11ラウンド（Σ2 i18n・Λ 数値の一貫性）:** 修正: ボルケーノの日本語ヘルプで閾値線の向きが逆、交互作用説明の「年齢」固定、日本語の無いメッセージ9件（マルチStudyバナー、ラウンド10の警告類）、誤字（遙伝子・幅げる）、中国語UIでフォントが選ばれない（キー不一致）、Top-Nヒートマップが有意でない遺伝子を含みKPI/Volcano/KEGGと不一致（有意DEGのみ・padj→|LFC|→安定順）、定数遺伝子のz-scoreがノイズ色、Vennが方向・基準群を変えても古い図のまま（設定署名で破棄）、複数StudyのVennが選択した基準群と別の比較を使う、メタ解析Venn/UpSetがヒートマップの最小比較数・meta padj条件を無視。未修正: ノートブック/manifestのUp/Down件数が解析時の閾値のまま（閾値変更後に古いと明示されない）、サンプル数警告が日英併記の固定文でattrs/provenanceに入る、『サイドバーで閾値を変える』案内とスライダー表記の不一致、用語ゆれ（比較群/基準群/検体群）、ATAC図のnot_significant/not_tested混在、定数遺伝子のr=nan表示、ボルケーノ/MA軸にtest vs refの向きが無い。テスト: test_round10_error_handling.py（ヒートマップ・Venn署名・ja文言）。
- **2026-12-09 第12ラウンド（Θ テストスイート監査・変異テスト約95件）:** 修正: `.to_csv(index=False)`系18箇所に改行コード指定が無くZIP内CSVがOS依存（全てLF固定、ガードを全to_csv対象に拡張）。追加テスト（test_round12_coverage.py）: RNAカウント入力検査（負値・小数）、CPM/log1p/TPMの数値、file_checksumが大容量入力の全バイトを対象にすること、md_textの各エスケープ文字。未対応の生存変異（要テスト追加）: run_class_oraのbackground引数と遺伝子集合の背景との交差・小集合警告、brim_multiomicsのinner結合/種不一致エラー/一致率警告、TFのmin_targets・alpha境界、ATACのpromoter overlap(start<=tss<end)境界・長さ0のpeak、メタ解析のFisher法とmin_studiesスライダー、export_peaks_as_bed（本番未使用）、弱いテスト: test_atac::bed_export_excludes…、test_safe_text::markdown_active…、ソース文字列ガード数件。
- **2026-12-09 第13ラウンド（種の警告・空mapping・検証）:** 修正: Load後に種を変えても無反応（警告）、peakが1つも遺伝子に対応しない場合に『完了』と表示（警告）。追加テスト: ORA runnerの引数、プロモーター距離の半開区間、長さ0のpeak、TFのmin_targets/alpha境界、種不一致。**検証（新規）:** validation/ground_truth.py（既知の真値を持つ合成データ生成と評価指標）、tests/test_validation_synthetic.py（null較正・検出力・方向・反復数/効果量依存・ref/test入替・ATAC・RNA×ATAC統合の設計回収・ORA）、validation/generate_validation_report.py と docs/validation_report.md（5 seeds）。限界: 合成データ（NB仮定）のみで、実データ・R DESeq2との一致は未検証（Rがある環境では validation/synthetic_deseq2_comparison.py）。
- **2026-12-09 第14ラウンド（テスト品質監査 Θ）:** 変異テストの指摘のうち、prepare_count_matrix・normalize_counts・file_checksum・LF CSV・ORA runner・TF境界・promoter半開区間などは第12ラウンドで対応済み。今回追加: 統合のinner join（RNAに無い遺伝子のedge破棄）、RNA記号の前後空白、代表peakのタイブレーク（同padjなら|LFC|大）、一致率0.8の警告境界、NAフラグ(pd.NA)の扱い、BED出力の完全一致とlfc_is_na除外。メタ解析のFisher法＋BH＋方向フィルタの値をscipy/statsmodelsの期待値と照合するテストを追加。**未対応（記録）:** UI側の最小スタディ数（3スタディ）、run_degの対比(contrast)を記録するfake、ソース文字列に依存するガードテストのAST化、ローダのホワイトリスト漏れ検出、module-scoped fixtureのdeepcopy化、PyDESeq2のバージョン固定（rtol 1e-6）、`export_peaks_as_bed`は本番未使用（テスト専用）。
- **2026-12-09 第15ラウンド（実データ形式の入力）:** 修正: HTSeq `__no_feature` 等・STAR `N_*` の集計行を遺伝子として読み込んでいた（ライブラリサイズ・CPM・PCAが歪む）→除外して通知とmanifest(`input_cleaning`)に記録、featureCounts の `#` コメント行と Chr/Start/End/Strand/Length 注釈列・単独 Length/Entrez 列をサンプル扱いしていた→無視して通知、拡張子と区切り文字が不一致のファイル（.csvのタブ、セミコロン等）をヘッダーから判別、転置行列の疑い警告（サンプル>遺伝子かつ>20）、複数スタディで共通遺伝子IDが最小スタディの50%未満のときの警告（symbol/Ensembl混在・バージョン接尾辞）、ATACのピークID表記 `chr1-100-200`/`chr1_100_200`/前後空白を受理、列モードの別名(seqnames等)受理、width/score/summit/strand/length列はエラーで明示。追補: Excelの末尾空列・空行を除去、Rの write.table 形式（ヘッダーが1つ少ない）には対処法を示すエラー文、annotate が独自peak_id（peak_1等）まで座標形式に書き換えていた問題を修正（座標形式のIDのみ更新）。**未対応（記録）:** Excelの千桁区切り、mappingファイル側のchrom/peak_id標準化、R DESeq2出力のDAR表の直接読み込み、BEDをDAR表に上げたときのエラー文言、`TP53;MDM2` のような複数遺伝子セル、UTF-16/Shift-JIS の扱いの不統一。
- **2026-12-09 第16ラウンド（規模・性能 λ2）:** 修正: VSTを毎rerunで再計算（60k遺伝子で20〜30秒×複数タブ）→同一行列ならsession内キャッシュ、ATAC DARが n_cpus=1 固定（30万peakで8分超）→n_coresに追従、メタ解析の行ごとapply（60k×6で約28秒/rerun）→ベクトル化（scipy combine_pvalues と一致をテスト）、DEG表が上位100件だけ表示される旨を注記。**未対応（記録）:** Export ZIP・ATAC結果CSV・バッチDEGのCSV/ZIPを毎rerunで生成（76k遺伝子×24・30万peakで11〜14秒/rerun、`st.download_button`のdata呼び出し形式はStreamlit最小版>=1.50での対応を要確認）、図のPNG/SVG/PDF書き出しが装飾変更ごとに再実行（60k点で約6秒）、統合edge表のメモリ（100万edgeで約0.9GB、categorical化で約55%減）、read_peak_gene_mappingのiterrows、Level3のbuild_peak_setsの再計算。
- **2026-12-09 第17ラウンド（ドキュメント・UI文言のずれ μ）:** 修正: QCタブの正規化説明（サイドバーではなくアップロードタブ、DEGは常に生カウント）、ATACヘッダーの『統合は後続Phase』、ATAC事前フィルタの『全サンプル』→比較する2群、閾値スライダーの『p-value』→『padj閾値』と、それを案内する4つのメッセージ、交互作用の必要サンプル数、『TFタブ』→『ネットワーク→TF活性』、『Run All』→『Run All Selected』、日英混在のタブ名、README/CHANGELOG/AGENTS/ARCHITECTUREの記述（新ZIPメンバー・有意性規則・Streamlit非依存モジュール一覧・存在しないdocs参照）、motifの `<=` 表示ラベルの明記。**未対応（記録）:** 入力ファイル・統合の英語のみのエラー文（日本語UIでも{error}部分は英語）、マルチStudyでLow-countフィルタが効かない旨の注記、ARCHITECTURE.mdのモジュール一覧・更新日の全面更新。判断: `st.download_button` のdata呼び出し形式は、クリック時に別スレッドで走り`st.session_state`が読めず空のエクスポートになる恐れがあり、実ブラウザでしか検証できないため採用しない。
- **2026-12-09 第18ラウンド（極端な数値・退化した結果 ν）:** 修正: RNA countの桁あふれ（列合計がint64で巻き戻り、誤CPMで受理／「合計ゼロ」と誤表示）を、値と列合計が2**53超なら拒否に変更。UpSet（3箇所）が同一所属の遺伝子が複数あるだけで例外を出し以降のタブが消える問題を `draw_upset_figure`（subset_size="count"、1グループは案内表示）で解消。ORAの重なり0件が `'list' has no attribute 'empty'` になり統合の `zero_overlap` が働かなかった点を修正。GSEAの全スコア同一（gseapyのRustパニックでスレッドが落ちる）を事前に案内して停止。火山プロットが検定可能な遺伝子0個のとき案内表示。ヒートマップ題名を実際の遺伝子数に、lasso選択の遺伝子名をmd_text経由に。テスト `tests/test_round18_numeric_limits.py` 10件、全体797件通過。未修正（記録）: 同形のUnicode正規化違いの遺伝子IDが別行になる、相関で定数遺伝子のとき「Significant: No」とr=nan表示とダウンロード、Gene Plotのfacet名が `=` を含む遺伝子名で切れる、相関の保存ファイル名に遺伝子名が無加工で入る（いずれも低優先）。
- **2026-12-10 第19ラウンド（ATAC・統合の退化入力／状態・操作順 ξ）:** 修正: ATACの種・ビルド・窓幅が、ATAC結果のリセット後に黙ってHuman/hg38の既定へ戻りマウスのpeakをヒトゲノムで注釈していた問題（未描画ウィジェットの状態を維持）。コントラスト／しきい値変更で結果を捨てた後もKEGG/GO/TF/DeconvolutionのログがManifest・notebookに残る問題。TPM非選択時に前データの遺伝子長が残り、次のTPMで黙って再利用される問題。`standardize_chromosomes` が他行の染色体表記でpeak_idを書き換える問題。統合quadrantの除外集計から漏れていた「RNA非有意かつ対応peakなし」を追加（`missing_atac_coordinates` はpeak数でありgene数ではない旨を明記）。DAR解析でpeakが20未満のとき（median-of-ratios）警告。契約不一致・DARのlog2FC欠損・ヘッダのみのcount matrix・ユーザーmapping不一致のメッセージを具体化。HOMERの列不足の行を行番号付きで拒否。相関で定数遺伝子のときn/a表示、Gene Plotの`=`入り遺伝子名、相関の保存名、Unicode正規化違いの遺伝子ID（NFCで合算）。テスト `tests/test_round19_state.py`、`tests/test_round19_atac_messages.py`、全体810件通過。未修正（記録）: TF活性・Deconvolutionはカウントのみに依存するのにしきい値変更で破棄される、再読込後にグループ名入力欄（`gn_*`、`n_groups_input`）が前データのまま残る、ユーザーmappingがMACS形式IDや裸の染色体名と一致しない（座標での照合は未実装）、極端に長いpeak（chr1 0–2^63）の無警告受理、motif BEDのファイル名が`%g`書式でしきい値近傍が衝突、ユーザーmappingの重複行がmapping_edgesに二重計上。
- **2026-12-10 第20ラウンド（過去の未修正の回収・エクスポート安全性 ο）:** 修正: ユーザーmappingの重複行を1 edgeとして扱う、motif BEDのファイル名のしきい値書式を `.10g` にして近い値の衝突を防ぐ、`md_text` が行頭のブロック記号（# - > | 番号付き等）と生URL（`://`）を無効化、統合notebookのJSONをコードフェンスで囲む（グループ名のHTML／リンクがそのまま解釈される問題）。テスト `tests/test_round20_leftovers.py`、全体812件通過。未修正（記録）: 全CSVに数式中和がない（遺伝子名・サンプル名・peak IDが `=` `+` `@` 等で始まるとExcelで式になる。取込時の警告か専用ヘルパーで対応、アポストロフィ付与は自身の再読込を壊す）、CSVにUTF-8 BOMがなく日本語ExcelでShift-JIS解釈の文字化け（BOMを付けるとfile_checksumの対象バイト列も合わせる必要あり）、名前の中の単独``がCSVを再読込不能にし manifest の input_genes が誤る（lineterminatorはLFに統一済みのため引用されない）、バッチ単独DLのファイル名 `{group}_vs_{group}.csv` に `/` `:` を含む群名がそのまま入る（未確認）。再現できなかったため取消: 新データのLoad後にグループ名ウィジェット（`n_groups_input`、`gn_*`）が残るという指摘。
- **2026-12-10 第21ラウンド（CSVの安全性・日本語Excel対応・共同研究データ受け入れ準備）:** 修正: 全CSV（ZIP・単独DL・Batch ZIP・motif）で、先頭が `= + @ タブ CR`（および数値でない `-` 始まり）の遺伝子名・サンプル名・群名・peak ID・列名に先頭アポストロフィを付与（`brim_safe_text.csv_safe`、`.pipe(csv_safe).to_csv`）。全CSVにUTF-8 BOMを付与（`download_button` ラッパー、`zip_entry_data`）し、manifestのcount matrixチェックサムはBOM込みのバイト列で計算。バイト列のまま書く参照ID表はBOMなし（ハッシュが別記録のため）。`docs/data_intake_checklist.md` を追加（共同研究データ依頼・受け入れ確認）。テスト `tests/test_round21_csv_safety.py`、全体817件通過。注意: `=` 等で始まる名前は書き出し後に再読込すると先頭にアポストロフィが付く。
- **2026-12-10 第22ラウンド（共同研究データ受け入れ準備・規模確認 π）:** 追加: Single Studyの読み込みに「小数のカウントを整数に丸める」オプション（既定オフ。Salmon/RSEM/tximport の推定カウント用。丸めた個数と最大変化量を画面とmanifestのinput_cleaningに記録）、`gene_name` `gene_symbol` `symbol` `gene_biotype` `biotype` `gene_type` `description` を注釈列として無視、小数拒否メッセージにオプションの案内を追加、`.streamlit/config.toml` の `maxUploadSize` を1000MBに（既定200MBではピーク数十万〜100万×多サンプルのカウント表が入らない）。`docs/data_intake_checklist.md` を更新。テスト `tests/test_round22_estimated_counts.py`、全体823件通過。規模の実測（合成データ、4コア）: RNA 遺伝子6万×60サンプル DESeq2 fit 52秒＋Wald 3.5秒、ATAC ピーク30万×24サンプル run_dar 285秒、注釈（プロモーター9秒＋最近傍TSS4秒＋統合）約20秒、ピークカウント表読込（30万行・36MB）15秒、DAR表読込3秒。ライブラリ側は実用範囲。未対応（記録）: Export ZIPは画面操作のたびに再生成される（規模が大きいと10秒超）。ボタンで生成する方式はdownload_buttonの挙動が実ブラウザでしか確認できないため見送り。Multi Study読み込みには丸めオプションがない。メモリ: ATAC ピーク30万×24サンプルのDAR実行中、pythonプロセス全体のワーキングセット合計は約2.2GB（6秒間隔のサンプリング最大値。概算）。UIの再実行コスト（毎回のExport ZIP再生成など）は含まない。実データ（共同研究データ）でのID表記・列名の癖は届いてから確認する。
- **2026-12-10 拡張（ATAC優先順位①〜④・ユーザー指示で着手）:** 各群2サンプルでは個々のpeakが有意にならず「差のあるpeakが0個」だけが残る設計向けに、(1) 遺伝子セット全体のaccessibility変化を並べ替えで検定する `brim_atac_sets.py`（Streamlit非依存。強度依存の傾向の除去は選択可、同梱KEGG／貼り付け／GMT、入力が変わると結果を破棄）、(2) p値の分布の点検 `brim_atac_diagnostics.py`、(3) 統合の証拠表の遺伝子リスト絞り込み `brim_multiomics.filter_by_gene_symbols`、(4) bigWigのシグナル表示 `brim_bigwig.py`（純Python読み取り・追加依存なし・信頼できない入力として検査）を、画面・Export・manifestとともに追加。設計・不変条件の確認・限界・OPEN QUESTIONS・監査の記録は `docs/atac_gene_set_test_design_20261210.md`。テスト: `tests/test_atac_sets.py`、`tests/test_atac_sets_ui.py`、`tests/test_atac_diagnostics.py`、`tests/test_bigwig.py`、`tests/test_atac_bigwig_ui.py`。**A/B監査（2026-12-10、3回）:** 初回と第2回は、AもBも条件付きNO-GO。第3回は、Aが条件付きGO（統計に欠陥なし。文言・文書の修正とユーザーの裁定が条件。AGENTS.mdではGOではない）、Bが条件付きNO-GO（bigWigの窓の作業量が有界でない件、I-6.1の裁定）。是正（文言、bigWigの作業量の上限と例外処理、エスケープ、多重検定の範囲、`csv_safe`の拡張、試験の追加、記録）を実施。是正後のA/Bの判定は未取得。**ユーザーの判断が残る点:** (a) 遺伝子の値（peak平均）とI-1.4の裁定、(b) 次項のTFの2つの変更をRNAのみの画面の例外として認めるか、(c) bigWig読み取りの独立実装との照合を公開前に必須とするか、(d) 共有サーバーでのパス入力の扱い、(e) 未公開のコミットの作り直し、(f) 公開文書にある一般的な動機の文言（「各群2サンプル」など）を中立にするか。**同じコミットに含まれる、この設計の外の変更:** TF Activityの「群の差」タブ（最後のタブとして追加。RNAのみの既定の表示は変えない）と、TPM選択で遺伝子長が無くlog1p(CPM)に切り替わったときだけ数値が変わる対数の二重適用の修正（`tests/test_round23_tf_group_difference.py`、`tests/test_round24_tf_log_scale.py`）。I-6.1の例外にはユーザーの決定が要り、この記録には残っていない。
- **2026-12-05 最新の現在地:** 以降にある旧Next taskや「未接続」はその時点の履歴。この記載が優先。Phase 7のID保持・M25参照の明示変換・partial比較は製品コードへ実装し、ローカルの指定テストとA/Bローカル限定GO、C判断を完了。新経路はmouse/single studyの明示選択のみで、参照・入力・条件・少数検体の警告を記録する。一般の0件mappingと通常RNAの極大countは未修正。
- **OPEN QUESTION（2026-12-05、Streamlit 1.39）:** 別フォルダにStreamlit 1.39とその依存を用意し、Single Study選択時に `st.button(..., width="stretch")` が未対応でTypeErrorとなることを確認。変更前commit `28690ce` のアプリcopyでも同条件で同じエラーを再現したため、今回のID変更に固有とは判断しない。依存は現行環境と異なる別セットであり全環境の証明ではない。要求version `>=1.39` と実挙動が不一致。今回のSingle Study・ID保持代表経路の幅指定と入れ子表示を修正し、1.39隔離環境で人工入力からDEG結果の画面表示まで確認。色設定の内側の折りたたみは廃止。Multi Study等には未修正のwidth指定が残り、全画面互換性は未確認。依存下限変更やテストskipは行っていない。
- **設計再監査:** Cの具体的な入力契約・失効・provenance・受入条件は `docs/phase7_dar_na_roundtrip_design_20261207.md`。A/B双方の設計GOとCの実装判断は2026-12-07に完了。
- **DAR欠損フラグ再入力修正の実装・事後監査（2026-12-07）:** `brim_atac.py`・`Bulk_RNAseq_Analyzer.py`・新規 `tests/test_dar_roundtrip.py`・`tests/test_dar_roundtrip_ui.py` に実装し commit 06596e5 でpush。両flag厳格解釈、重複・mapping衝突・値矛盾の拒否、再分類、明示flag時のtransform記録（validation JSONとmanifest到達をUI試験で確認）、DAR検証の各試行前および例外時の旧結果失効（アップロード保持）。tests全体567 passed。事後監査はサブエージェント2名（A=コア、B=UI/state）で実施し双方GO・致命欠陥なし。ただしプロジェクト規定A/Bと同等の独立性は保証できず、Cの判断は同一セッション内の記録。既存テストの削除・skip・弱化なし。**残る既知の限界:** pvalueありpadj NA行はLevel 1統合で`atac_not_tested`になることを合成試験で確認済み（追加）。motif peak集合とORA gene set/背景でも未検定除外を合成試験で確認（A/B事後監査GO、A変異試験で回帰検出を確認）。TF下流は同じ`n_atac_tested_peaks`を使うが専用の再入力試験は未実施。未了の軽微点: lfc_is_na起因の下流除外・実mapping経路（brim_atac peak-gene edge生成）経由の再入力は未試験。UIはヘッダ不正・不正flag値・アプリ実出力CSV再入力・flagなしJSON無変更をAppTestで確認済み（追加）。gzip入力はHEAD由来の既存挙動。ヘッダ不正時は再描画ごとに失効処理が走る（無害）。実データ精度・Phase完了の証明ではない。
- **配布・全体試験・R/Python合成比較の記録（2026-12-07）:** 追加後の最新状態でtests全体573 passed（7 subtests、約27分）。Python 3.12のまっさらな仮想環境で `pip install -r requirements.txt`（約4.5分）と `streamlit run` のhealth/トップ応答、基準線とDAR関連38 passedを確認。ただしWindows portable配布物はリポジトリに未作成で、Phase 0.5以来の前提として未確認のまま（起動手順はPython/pipを要する）。画面の手動操作は未実施。合成真値（5000遺伝子、3対3と2対4）でR DESeq2 1.46.0とPyDESeq2 0.5.4を同設定で比較し、LFC相関>0.99999999、最大LFC差0.002以下、有意判定の不一致は201〜333件中2〜3件、真値に対する誤差・TP/FPはほぼ同じ。2対4ではPyのpadj NAが97多く、独立フィルタのしきい値差（baseMean 1.46対1.83）で説明できるが、dispersion/p値の小差の原因は未特定。単一の合成設定の結果で、精度保証ではない。結果は非公開workspaceの `R_Python_合成真値比較_20261207.md`。A/B監査はGO（文言訂正条件付き。PyDESeq2のlowessは独自実装で引数順は逆でなく、R実装との窓幅・反復の差とfallback欠如は未発動の相違として残る。しきい値差は際どい判定で他データへ一般化しない）。p値差の追跡: 最終dispersionはほぼ一致。PyDESeq2 0.5.4のWald検定は平均muを`min_mu`で下限処理せず（DESeq2は下限処理）、この差で低count遺伝子のSEが大きめになる。muのみ下限処理する介入でSE差は2対4・3対3とも解消（309→1、18→1）、2対4ではp値・NA・判定もほぼR一致、3対3ではp値の残差（log10で最大0.13）が残る。DESeq2側C++のソース未確認、PyDESeq2 0.6/0.7での挙動は未確認（要件は<0.6）。ライブラリは変更せず（A/B監査GO）、ユーザー判断で対応は注意書きのみ: DEG結果画面に日英の注意文を追加し、READMEにも記載、表示テストを追加。上流報告・PyDESeq2版更新は行わない。実データGSE157359のLFC差(最大0.077、符号逆転30)の原因（非公開記録、A監査GO）: PyDESeq2 0.5.4の分散傾向線の当てはめはdispersionが下限(1e-6以下)の遺伝子も最初に含み、DESeq2は除外するため、傾向線がR比で約6%低くなる(a1 3.33対3.56)。傾向線の当てはめだけをDESeq2方式にするとLFC差>1e-3の遺伝子は11585→3、符号逆転30→2、Wald下限処理も加えるとSE/padj NAがR一致。残るLFC差(最大0.045)は3遺伝子のoutlier判定の境界。単一データ、PyDESeq2変更なし、BRIM対応は注意文のみ（ユーザー判断）: DEG結果画面の日英注意文とREADMEに傾向線の差の説明を追加済み。比較は `validation/synthetic_deseq2_comparison.py`（合成データのみ、R任意）と `tests/test_synthetic_deseq2_comparison.py`（R不要の3件）で再現可能。
- **Next task:** DAR欠損再入力修正は上記のとおり実装・事後監査完了（上記の限界を除く）。次はORA/TF/motif下流の未検定確認など残る限界のトリアージ。新Phaseへは進まない。
- **前のNext task（設計段階）:** `brim_atac.py` のDAR表入口で、保存済み補完値とNA flagsの再入力時に欠損を失い得る問題について、まず修復設計とA/B事前監査のみ行う。明示flagsの型・有無・片側欠落・数値NAや補完値との矛盾・無効時停止、flagsなし外部表との互換、0/1-based変換、出力/provenanceと全行一致を合成fixtureで具体化。未検定は未検定として保持し、推測で補完・既存テスト弱化・生データ公開はしない。設計が合意されるまで製品実装しない。partial、formal case、原著再現、個体/QCやR/Python差の原因・精度の合否は未完了。
- **C判断（2026-12-06、DAR欠損復元）:** 保存済みATAC DAR表のpadj/LFCには欠損補完値があり、既存DAR読込はNAフラグを数値の欠損から再作成するため、そのままの再入力は禁じる。保存表と別プロセスrawのhash、一意ID、全行NA mask・未補完値を照合し、フラグ真のpadj/LFCだけをNAに戻す非公開の別CSVを新規作成する。行順・座標・他列・非対象値を保ち、前後hashと復元数を記録。通常DAR入口へ0-based操作仮定で再読込し、全行の欠損フラグ・分類・統計値・座標と元表を照合する。非盲検の探索準備であり、新しい統計値計算や座標起源の証明ではない。製品コード・入力契約は変更しない。A/Bが証拠を再審査し両者GOまで統合しない。実データ・派生CSVは公開repoに置かない。
- **探索準備の経過（2026-12-06）:** 非公開DAR表は復元CSVの通常入口readbackで253,707行の座標・分類・NA mask一致、padj NA 182,008件。RNA 43,629 IDとM25 55,401 IDは一意、共有42,168、RNA padj/LFC NA 19,477/19,472は別processのraw maskと一致。A/Bは非公開探索の開始に限定GO。アプリ実操作の最初の試行はmapping後に画面再描画がなく中断し、成功ではない。再描画を入れた再試行のログにはLevel 1統合の画面操作に到達したと記録されるが、結果stateの確認より前のログで、結果表・hashが残らずLevel 1結果の存在と内容は未検証。partial比較がAppTest制限1800秒を超えたため未完了として当該processを停止し `INTERRUPTED_TIMEOUT.txt` に記録。Level 1結果も保存・監査しておらず成功結果ではない。処理時間・必要な対策をA/B/Cが判断する。記録はworkspaceの `gse157359_dar_na_restore_20261206/`、`gse157359_ui_integration_20261206_retry2/` と同名log。終了状態・FAILED記録・hashを確かめるまで成功としない。探索は非盲検、座標は0-basedの操作仮定、n=2対4、正式caseや独立精度証明ではない。
- **partial性能試作（2026-12-06、C判断）:** 合成10,000 RNA/1,200 peakの一例ではmapped RNA絞り約24.10→2.67秒、共通summary一括化約23.71→4.18秒だったが、前者は未mapped不正値の拒否が失われ、後者は混合型・複数行の120例中12例で旧版とdtypeまたは欠損表現が違った。A/Bは製品反映NO-GO、Cは一括化と十分条件を証明できない条件付き高速化を不採用と判断。実データpartial未完了、製品解析ロジックは変更していない。詳細はworkspaceの `p7_semantics_probe_20261206.json`、`p7_batch_mixedtypes_20261206.json`、`p7_batch_benchmark_retry_20261206/report.json`。
- **保存証拠の独立監査（2026-12-06）:** A/Bは旧RNA/ATAC結果・欠損復元DAR等のファイルhashと以前の記録の一致を独立確認。旧recordのRNA padj/LFC NA 19,477/19,472、ATAC 182,008/0、Sham2/DD4、~conditionを確認。retry2の実行時入力hash・Level 1表・出力hash・完了markerは残らず、全行分類・結果値・共有率・該当bytesの実使用を独立検証できない。partialも未生成。記録 `C:/Users/moki/Desktop/ataq_bulk/GSE157359_探索証拠監査_20261206.md`。
- **Level 1限定探索の保存（2026-12-06、独立監査待ち）:** A/Bが事前に限定GOした `C:/Users/moki/Desktop/ataq_bulk/run_gse157359_level1_only_v2_20261206.py` が終了。非公開 `gse157359_level1_only_v2_20261206/` にCOMPLETEDとrecord、ZIP生成時に捕捉した出力10件を保存。担当者がrecord hashと全10ファイルhash一致、FAILED不在を確認。記録上はRNA 43,629行、DAR 253,707行、integration edges 173,376行、gene summary 43,629行。A/Bは上記に記載の範囲で独立に内部整合を監査済み。partialは実行しておらず未完了。少数n、非盲検、0-based座標仮定、個体対応/QC・権利/独立精度の未確認は維持。
- **C判断（2026-12-06、R比較準備）:** 既存 `C:/R/bin/Rscript.exe` はR 4.4.2、DESeq2/BiocManager未導入。公式CRAN/Bioconductorからworkspace内の新規専用ライブラリにlibを明示し非対話で取得・導入する。既存C:/R/libraryや利用者ライブラリ、repo環境は変更せず自動更新しない。取得元・依存・R/Bioc/package版・sessionInfo・ログを記録し、実データは送信しない。実データ解析前に~condition、Sham2/DD4、ratio size factors、parametric、alpha .05、独立フィルタ、Cook設定・許容差と差分の判断方法を固定しA/B事前監査する。同名設定の両実装が同じアルゴリズムとは仮定しない。失敗時は未実施のまま再判断。
- **C判断（2026-12-07、基準群の表現の限定調査）:** 現Phase Next taskを継続。同一RNA入力の検体順とversion/設定からfitなしで再構成したPy設計行列、Rのfactor指定によるmodel.matrixを確認する。どちらも旧runに保存された行列そのものではない。保存済hashを確認しzero対象・利用可能なCook/置換・収束flagを照合、未取得R情報は未確認。基準群の表現の影響は人工countsで同一counts/size factors/dispersion/contrastを固定しPyの基準群だけを変えてLFC・収束・警告を比較。実データの条件変更や製品コード変更はしない。分散の同義が証明されるまで数値比較しない。プロトコル・人工fixture・コードをA/B事前監査し、結果は因果/バグ/科学的正解と断定せず、A/B事後監査後Cが再判断する。
- **R/Python推定の一巡（2026-12-07、A/B限定GO）:** 実入力条件でfitなしの再構成ではRはSham基準、PyはDD基準だがcontrastはいずれもDD/Sham。旧runの行列そのものは未保存。合成100 geneの同一Py solverでcounts/sf/dispを固定し基準表現のみ変更、両方100件収束、最大LFC差2.66055e-6、最大mu差0.000193、符号逆転0。A/B独立再計算・hash確認。実データの最大差0.07671や30符号差の原因、正確性/bugは未確定。zero mask 43,629全行一致、R非zero pvalue NAとPy Cook flagはいずれも同じ5件だがp欠損の原因は未証明。分散値は定義と時点が同義と確定せず比較しない。非公開workspace `r_python_design_reconstruction_20261207/`、`synthetic_reference_basis_20261207/`、B監査 `audit_b_reference_basis_20261207/report.json`。
- **R/Python中間値の確認（2026-12-06、A/B限定GO）:** 同一入力・設定の両再計算は旧各結果の全gene・NA/±Inf・6統計の診断再現gateに合格。6 size factors、43,629×6 normalized counts、43,629 meansはR/Py間の診断tol超0、最大絶対差はそれぞれ3.77e-15、5.46e-11、4.00e-11。A/Bが独立照合。今回の差を単純な正規化値の違いで説明する根拠は見つからないが、原因特定や完全な同等性/精度合格ではない。分散4組は定義・refit時点未確認で保存のみ、Python独立filter threshold未保存、R matrixStats build警告。非公開workspace `gse157359_r_python_intermediates_20261206/`、A `audit_a_intermediates_20261206.json`、B `gse157359_intermediates_audit_b_20261206/report.json`。
- **R/PyDESeq2非公開RNA比較（2026-12-06、A/B記録整合GO）:** GSE157359 RNAをSham2/DD4、~condition、DD/ShamでR 4.4.2/DESeq2 1.46.0と既存PyDESeq2 0.5.4 raw比較。A/Bが43,629 ID、入力5・出力11 hash、6統計値NA maskと全行集計を独立確認。NA maskは全項目で一致。比較可能LFC 24,157件中30件で符号相違（各方法|LFC|最大0.01443/0.02186）、24,028件が診断的許容差1e-8+1e-6*|Python|を超過、最大絶対差0.07671。padj/LFC双方が比較可能な24,152件で両者ともpadj<=.05かつ|LFC|>=1を満たす遺伝子0。これは効果不在や精度合格の証拠ではない。R fit parametric、filter threshold .04594986、Cook除外件数未確定、matrixStatsはR4.4.3でbuilt警告。Pythonのsize factor/dispersion/filter中間値は未保存で差の原因・許容性は未解明。記録は非公開workspace `gse157359_r_deseq2_exploratory_20261206/`、監査A `audit_a_r_deseq2_20261206.json`・B `gse157359_r_comparison_audit_b_20261206/report.json`。非盲検/未QC、原著再現・真値・ATAC/partial/formal case/phase完了ではない。
- **R版DESeq2の隔離環境（2026-12-06）:** 既存C:/RのR 4.4.2を使用し、workspace `R_DESeq2_isolated_20261206/library/` にBioconductor 3.20・DESeq2 1.46.0を導入。初回はsourceのみのGenomeInfoDbDataがbinary指定で欠落し失敗、公式1.2.13 sourceを別途検査・hash記録後、専用libraryに追加して読み込み成功。既存R libraryは変更せず、500遺伝子の人工smoke成功。A/Bはworkspace `R_DESeq2_比較プロトコル_20261206.md` の設計範囲に限定GO。実データ比較コード自体は作成後に事前監査が必要で、実データ比較・独立精度は未実施。
- **非公開Level 1の独立監査（2026-12-06、A/B限定GO）:** COMPLETED/record/出力10件と入力のhashを確認。全mapping 233,703、統合edge 173,376、gene 43,629のNA・閾値・方向・class・遺伝子集計、代表peak/source edge IDsをA/Bが各自別式で照合し不一致0。RNAにmappingしたgene 32,243、RNA mappingなし11,386。旧RNA padj NA 19,477・ATAC padj NA 182,008。A/Bの報告はworkspace `audit_a_level1_full_20261206.json`、`gse157359_level1_audit_b_20261206/report.json`。幾何学mappingの全再計算・多重補正法そのものは未検証。非盲検、n=2/4、sex/TH未調整、0-based操作仮定、参照版差・個体/QC・権利を保持。原著再現/別実装の統計精度/partial/formal case/Phase完了の証明ではない。
- **CI・最終監査（2026-12-06）:** `de519d3`のGitHub Actions run `47608751735` はWindows/Ubuntu × Python 3.11/3.12の4環境で成功。A/BはSingle Study・ID保持代表経路の局所修正に最終GO（BはCIを独立確認）。他画面の1.39互換、実データ精度、Phase 7完了は対象外。
- **Streamlit 1.39局所修正（C判断、2026-12-05）:** Single Study・ID保持代表経路の幅指定と色設定の入れ子を修正。1.39隔離環境で人工ID入力→DEG結果1件と標準サンプル1件、現行1.67環境で新テストとID画面suite計9件および標準サンプル1件が成功。health 200。A/Bローカル限定GO。該当CIは後続記録のとおり成功。ほかの画面のwidth指定や全画面互換性・実データ精度は未確認。
- **CI・監査:** commit `bc76534` のGitHub Actions run `47578863671` はWindows/Ubuntu × Python 3.11/3.12の4環境で成功。A/BはID接続変更とCIに限定してGO。Phase 7完了・実データ採用・次Phase移行のGOではない。
- **検証:** 関連テスト307件成功（PyDESeq2警告13件）、画面suite 27件成功（警告1件）、追加変数の消去を加えた後の新画面8件成功（警告1件）、ローカルStreamlit health OK。人工参照と画像生成は該当画面試験でmock。監査A/Bはローカル範囲限定GO、全suiteの独立再実行ではない。


- **次PCでの再開手順（2026-10-02時点の履歴）:** 当時の共有commitは`60f7702`。別PCの既存cloneで
  `git status --short --branch`を確認し、未コミット変更がなければ`git pull --ff-only origin main`を実行する。
  `git log -1 --oneline`が`60f7702`以降であることを確認してから作業する。環境未作成の場合だけ
  `.venv`を作り`python -m pip install -r requirements.txt`を実行し、READMEの方法でアプリを起動する。
- **直近の作業:** commit `60f7702`で、同梱RNAサンプルの重複gene symbolがDEGで発生させる
  `cannot reindex on an axis with duplicate labels`を修正した。同名行のcountを既存規則で合算し、件数をUIとprovenanceに記録する。
  RNA 17件、ATAC 46件の関連テストが成功。Bulk RNAと同じ12サンプル・3群を持つ人工ATACデータを追加した。
- **マルチオミクスサンプルの手動操作:** UploadタブでRNAサンプルを読み込み、12サンプルを
  `Ctrl_1..4`→`Control`、`TrtA_1..4`→`Treatment_A`、`TrtB_1..4`→`Treatment_B`に割り当て、
  DEGは`Control`をreference、`Treatment_A`をtestとして実行する。Multi-omicsのATAC count matrixに
  `sample_data/BRIM_ATAC_bulk_matched_peak_counts.csv`を読み込み、同名サンプルを
  `sample_data/BRIM_ATAC_bulk_matched_metadata.csv`と同じ3群へ割り当て、同じcontrastでDARを実行する。
  peak–gene mapping入力には`sample_data/BRIM_ATAC_bulk_matched_peak_gene_mapping.csv`を使う。
  これらは機能確認用の人工データで、生物学的結論には使わない。
- **CI（2026-10-02時点の履歴）:** 当時`60f7702`のpush後のGitHub Actions 4環境は未確認だった。後の結果は下記CI確認を参照。
- **Phase 6で残っていた作業（2026-10-02時点）:** この実サンプルの手動UI経路確認に加え、motif結果ファイルの実アップロード経路と監査役A・Bの最終監査。
  これらが完了するまでPhase 6を完了扱いにせず、Phase 7を開始しない。

- **履歴: GSE157359 n=2の初回許可（2026-11-30）:** ユーザーはSham 2・DD 4を許可し、3以上が望ましく2では不確実性が大きいことの明示を要求。旧GSE204736調査は保持。GSE157359の事前資料確認中、既存Phase 7 validatorは各群3未満を拒否し、RNA IDとM25参照の完全一致0件（参照ID版番号を診断上除外すると42,168/43,629一致）と判明。元IDは未変更。試料対応・ID契約・座標・権利・validatorの取り扱いは未確定で正式case解析は未実行。A/B事前調査監査とC判断に従い、具体策を実装前に報告する。ローカル案 `C:/Users/moki/Desktop/ataq_bulk/GSE157359_Phase7_検証プロトコル案.md`。
- **少数検体対応（low-n-user-policy-2026-12-01）:** ユーザー最新方針: 各群1・2検体を受け付け、3検体以上を推奨。1対1は既存PyDESeq2で分散推定不能のため停止、1対2以上は強い警告付きで試行し成功は保証しない。通常RNA/ATACの選択群数・警告を結果/provenanceに記録し、比較切替時の下流結果を無効化。ATAC coreの既定呼出は従来どおり1検体を拒否、UIは明示opt-in。Phase 7 v1は3以上を維持し、v2は明示policyと少数例警告・v2 manifest検証を追加。A/B実装監査GO。関連テスト189件成功（PyDESeq2小標本などの警告あり）。正式GSE157359解析はID整合・試料・座標・権利等が未確定のため未実施。
- **ATAC数値安全修正（2026-12-02、commit `28690ce`をGitHubへ反映済み）:** countおよび座標の丸め・桁あふれを防ぐ検査と、TSS・距離計算の安全対策を追加。対象repoで関連140件成功、警告11件（PyDESeq2の分散傾向・少数検体の自由度）。架空データの画面通しは別作業コピーで成功。A/B反映後監査はローカル修正に限定GO（試験・起動結果は担当者報告に基づく）。大容量のメモリ、実データ適格性、正式検証・公開は未確認。極大値の一部は誤計算回避のため明示拒否。
- **Current phase:** Phase 6完了、Phase 7実データ検証・公開は未完了。ユーザー指定GSE157359を候補として事前確認中。1・2検体を受け付け3以上を推奨する少数検体対応は実装・関連テスト済みだが、GSE157359の正式採用・実データ解析は未実施。旧GSE204736、GSE167488、TCGAの調査は履歴として保持。
- **履歴: GSE204736の未解決事項（2026-11-30時点）:** ユーザーはAK009を同一pool検証から暫定除外しAK010～012の各群n=3を候補指定、正式採用は保留。原著metadataのRNA/ATAC `mouse_id`は該当3 batchで文字列一致するが物理的分取と独立性の証明ではない。公開ATAC行列にstart=0が1行あり座標規約未確定。RNA行列471列とTable 1の469件には行列のみ4件・表のみ2件の差があり原因不明。当時、GSE204736の実解析・統合・その調査に基づくアプリ変更は未実施。詳細 `docs/phase7_gse204736_candidate.md` と作業領域 `GSE204736_調査報告.md`。
- **Resume note (2026-11-30):** ATAC・RNAそれぞれ候補6列は公式試料titleと6/6一致。公開索引ではATAC患者ラベル3組が候補だがRNAとの個別対応は未確認。過去のGEO説明コード監査待ちは解消し、その後の索引照合は未完了。詳細は `docs/phase7_gse167488_feasibility.md`。
- **探索的動作確認（2026-12-03、C判断・A/B事後監査GO）:** ユーザーの希望により追加の試料対応調査を反復せず、提供済GSE157359のSham 2列・DD 4列について、RNAとATACを独立に `~condition` で探索的に動作確認する。正式case採用や全6組の同一動物対応・QC証明は行わない。RNAは元IDを保持し事前low-count filterなし、ATACは付属BEDとの全行照合後、元ID対応とhashを記録した別ファイルへ座標表記を整え、0-based half-openを操作上の仮定として明示する。両方でShamをreference、DDをtest、padj 0.05・|log2FC| 1.0を表示分類条件とし、ATACはmedian-of-ratios、prefilter無効。元データは変更せず派生物・結果は非公開。n=2、sex/TH未調整、原著モデルとの差、QCと試料対応、座標由来、ID版、権利の未確認を出力に残す。RNA/ATAC統合、mapping、正式v3 markerは行わない。形式・設定・元/派生hash・出力先を固定し、RNAとATACを別々に実UI実行してA/Bが行数・NAフラグ・結果分類・hashを照合した。RNA 43,629行、padj NA 19,477；ATAC 253,707行、padj NA 182,008。NAの原因と独立した統計精度比較は未確認。結果・詳細は非公開のローカル作業領域に保存し、正式caseは未実施。
- **RNA別プロセス検算（2026-12-03）:** 同じPyDESeq2 0.5.4を別コード・別プロセスで実行し、探索的RNA UI結果43,629遺伝子のID・NAパターン・比較可能な統計値と画面のstrict分類を照合。固定許容差を超える数値差と分類差は0、raw stat NA 19,472行のUI側元maskは補完済みで検証不能。A/Bが保存済み結果を独立照合し限定GO。同じ統計実装の経路検算であり、R DESeq2など別実装による精度証明、原著再現、formal case、paired/QCの証明ではない。生データと結果は非公開。
- **ATAC別プロセス検算（2026-12-03）:** 同じPyDESeq2 0.5.4を別コード・別processで実行し、253,707ピークの5統計のNA mask・許容差・inclusive分類に不一致なし。A/B事後監査GO。同一統計実装の経路検算に限り、R等別実装の精度や原著再現・paired/QC・座標真実の証明ではない。
- **設計監査進捗（2026-12-03）:** CはMulti-omicsの明示opt-in時のみRNA IDを保持する案Bを設計上の暫定優先案と判断。Aは設計GO、Bは条件付き設計GOであり、いずれも実装GOではない。Next taskは継続中。実コードに基づくID入力・symbol専用機能・状態失効・Windows参照読取の具体化後、A/B再監査とC判断を行う。詳細は非公開workspaceの設計メモ。実データ・formal v3は未着手。
- **OPEN QUESTION（2026-12-04、設計調査中）:** 隔離AppTestで、peak–gene対応付け0件のとき結果表示がKeyErrorになる欠陥候補を確認。実データ・実browser未確認。A/Bは観察と設計比較に限定GO、Cはcoreの公開返却値を変えずUI境界で正常0件を扱う案を優先。未実行/失敗との区別、再実行時の旧結果失効、0件CSV/ZIP/provenance互換は実装前監査が必要。製品修正・性能最適化は未実施で、Next taskとPhaseは変更しない。詳細な設計・合成記録は当PCの非公開workspaceにあり、GitHubには未反映。
- **ID接続設計（2026-12-04）:** 遺伝子ID保持とM25参照の明示変換、同一参照によるpartial比較の最小設計をA/Bが設計限定GO、Cが設計・監査完了と判断。実装前説明済み。詳細は `docs/phase7_id_connection_design_20261204.md`。実装・実データ統合・formal caseは未完了。
- **参照処理の部分実装（2026-12-04）:** 未接続の `phase7_id_reference.py` と合成テストを追加。固定M25参照照合、版番号除去・衝突拒否、派生参照とhash、座標検査を実装。関連40件成功、A/Bは参照部品のみ事後GO。画面・partial入口・状態失効・実参照への新処理適用は未実施。Next taskは継続中。
- **OPEN QUESTION（2026-12-04、RNA極大count）:** 監査Aは架空値 `[2**63+1, 2**63-1, 1]` を既存 `prepare_count_matrix` に与えると負値への桁あふれ後に受理される例を再現。通常RNA経路は未修正。新ID入力の隔離試作は整数精度の安全範囲外を拒否するが、本番接続・全入力安全性は未確認。修正方針と優先度は現在のNext taskから切り分けて要判断。
- **C判断（2026-12-05、製品差分）:** 同Phase 7の現Next taskとして、A/B隔離試作限定GO後、必要なID保持・明示参照変換・partial比較と合成テストを現repoへ選別移植する。移植後に同じ差分で新経路、旧RNA-only/ATAC/統合、v1/v2/CLI、少数nの回帰を実行しA/B事後監査を受ける。実データ、正式case、独立統計精度、通常RNA極大count、一般の0件mappingは別途未解決。1.39/CI未実行なら未確認と明記。製品完成・公開の承認ではない。
- **Next task:** 同Phase 7で上記の設計に基づくID保持・明示参照変換・partial比較入口の実装と合成/既存回帰テストを行う。着手前に必要なA/B監査条件を確認する。既存RNA-only/v1/v2/CLIを維持し、正式実データ・試料対応/QC・座標・権利は別途判断。
- **P7.10手順逸脱:** 静的公開資料の検索の一部をA・B双方の事前GO受領前に実行した。後にA・B計画GO、初回事後監査B GO・A条件付きNO-GO、C是正判断後にA・B独立再監査GO。履歴と再発防止策は上記文書に記録。追加ファイル・live APIの試料metadata取得、個別照合、症例選定、解析、公開は行っていない。
- **P7.1入力契約（C判断）:** gene_symbolではgene ID単位の比較が曖昧なため、標準化済みのunique canonical gene_idのみを受理し暗黙変換しない。full edgeの`multiple`はpromoter+nearestの整合する証拠のみ許容する。具体的な拒否条件と追加テストはPhase 7計画§3に記録。
- **P7.1 RNA欠落（C判断）:** RNA結果にないmapped geneはnot-testedと区別して`not_in_rna_results`に保持し、Jaccardから除外。共有ID 0件は停止、80%未満は警告。詳細・テストはPhase 7計画§3。
- **P7.1完了（2026-11-28）:** 比較専用純粋関数とsynthetic testを実装。full edgeを入力DAR/referenceから再構築して内容を照合し、未検定・RNA不在・unmappedを区別する。ローカルPython 3.12の関連77件と全体308件が成功。実装commit `f6087b0`のGitHub Actions run `46191886709`はUbuntu/Windows × Python 3.11/3.12の4環境すべて成功。A・B最終GO、CがP7.1完了とP7.2着手を判断。実データ・CLI・外部通信には未着手。
- **P7.2完了（2026-11-28）:** 検証専用ローカルCLI、排他的予約・未完了/完了marker・hash検証、型付きcontrast/transform settings、合成I/Oテストを実装。関連106件成功。実装commit `cdaf2a0`のGitHub Actions run `46217008356`はUbuntu/Windows × Python 3.11/3.12の4環境すべて成功、A・B最終監査GO、Cが完了とP7.3の限定着手を判断。実データ検証・HOMER互換性確認・公開は未完了。
- **P7.3完了:** 未記入templateと検証専用offline validatorを実装。実装commit `8850d07`でPython 3.12関連157件成功（分散推定の警告3件）、GitHub Actions run `46222558379`の4環境成功、A・B最終GO。CはP7.3完了とP7.4の限定作業を判断。実データ取得・外部通信・公開は行っていない。
- **P7.4完了:** protocol再検証と宣言hashの形式・対応を検査するoffline validatorを実装。commit `31596e3`でPython 3.12関連197件成功（分散推定の警告3件）、GitHub Actions run `46282245107`の4環境成功、A・B最終GO、Cが完了を判断。実ファイルの存在・内容hashや実データ検証は未確認。
- **P7.5完了:** 公開資料による候補比較を`docs/phase7_public_candidate_review.md`に記録、A・B最終監査GO。CはTCGAを公開資料の詳細調査対象として暫定優先しP7.6を決定。本採用や取得の許可ではなく、同一biosample・2群各3組・権利等は未確認。GSE74912原著のhg19版は現行build条件に不適合。GEO一部ページは検索保存表示に依存し、直接再確認が必要。
- **P7.6完了:** 公開論文・GDC資料・公開チュートリアルの詳細調査を`docs/phase7_tcga_public_metadata_review.md`に記録し、A・B再監査GO、C完了判断。食道がん2群を暫定優先するが1:1・独立性・raw count・anchor・利用条件は未確定。次の補助資料1件の取得・確認にはユーザーの明示許可が必要。
- **P7.7完了（ローカル記録）:** ユーザーの明示許可を得てData S1を1件だけローカル確認。A・B独立確認とC判断: ドナー単位のRNAデータ有無とATAC組織片・技術反復の項目はあるが、RNA側sampleとの厳密な1:1対応はこの資料だけでは証明できない。原本・個別参加者情報はrepositoryに含めない。候補の本採用・研究count取得・解析・公開は未実施。
- **Status:** Phase 4完了（2026-09-20）。commit `d2674ec`のGitHub Actions（run `35507389636`、
  Ubuntu/Windows × Python 3.11/3.12の4環境）は成功。監査役A・Bの指摘（ORA背景遺伝子の
  定義・件数の表示、`mixed_accessibility`の方向非依存ラベル、README/CHANGELOG/PLANの整合、
  contrast未指定テスト）を是正し、A・B再監査で双方GO。Level 2/3のUI・処理・exportは追加していない。
  是正commit `7aa6da5`の4環境CIも成功。監査役Cの判断（2026-09-20）: Phase 4はCI成功をもって
  クローズし、DAR contrastの取り違えは検出不能であることをREADMEとUI注記に明記（文言のみ）、
  ORA結果CSVの上書きは文書化のまま許容（Phase 5でORA exportを触る場合は実行ID付き名称を検討）、
  ローカルPython 3.9環境の失敗はCONTRIBUTING.mdの3.11/3.12要件どおりで許容とした。
- **Last implementation commits:** `2c9acd1`（Phase 4 Level 1 integration UI、local ORA、共有
  export/provenance）、`e2922b9`（Integration provenanceとORA履歴）、`d2674ec`（ORA背景説明）。
- **Last verified CI:** run `35509331905`、`7aa6da5`（A・B GO後のPhase 4是正commit）、
  4環境すべて成功（2026-09-20確認）。run `35507389636`（`d2674ec`）も4環境成功。
- **Phase 3 completion:** 監査役A・Bが最終GO、`e43801f`の4環境CI成功（run `35482053565`）。
  計画判断は監査役C（gene ID共有0件のみ停止、80%未満は強い警告、双方未検定は
  `both_not_tested`）。詳細は設計書§6.3・§8・§10と`docs/phase3_implementation_plan.md`。
- **Phase 4 gate:** 監査役A・Bはcommit `0984639`のPhase 4計画にGOを発行済み。
- **Verification:** Integration関連4テストファイル（enrichment / integration UI / multiomics /
  ATAC UI）18件がローカルで成功。全体テスト122件のうち9件は、ローカルPyDESeq2 0.4.12の
  API不一致（`DeseqDataSet`が`design=`を受けない）による既知の失敗で、Phase 4変更起因ではない
  （CIでは全件成功）。
- **Phase 4 completion audit:** 監査役A・Bとも再監査でGO。Aは以下2点をPhase 4完了の
  ブロッカーではないと判断した。
- **OPEN QUESTIONS:** なし。残存事項（非ブロッカー）: 設計書のLevel 1/2/3ステージ1行表示は
  未実装（Phase 5で扱う）。DAR contrastのラベルは利用者入力のため、入力誤りはデータから
  検出できない（ラベル未指定・不一致は実行を拒否する）。
- **Phase 4→5 transition audit:** 監査役Aは実装CONDITIONAL NO-GO・計画のみGO、監査役Bは
  CONDITIONAL NO-GO（実装前にCの決定と着手記録が必要）。指摘の設計上の論点9件とBの質問3件を
  監査役Cが決定し、`docs/phase5_implementation_plan.md`に記録した。
- **Phase 5 gate:** 監査役A・Bが`docs/phase5_implementation_plan.md`（§5・§5.9の追記反映済み）にGOを発行し、
  監査役Cが着手を決定した（2026-09-20）。GOの内容: D1は不変条件I-1.5の明確化であり再解釈ではない
  （A・B確認）。Level 1再実行時にORA・TF・motifのsession結果を消去するPhase 4挙動の変更は承認済み。
  Phase 5実装の完了は、実装後監査で監査役A・Bの両GO（コード・テスト・export/provenance・CI）を得るまで
  宣言しない。Phase 6へは進まない。
- **Phase 5 implementation status:** 計画書§7のステップ1〜7を実装した（`brim_tf_integration.py`、Integrationサブタブの
  レベル2 UI、`tf_collectri_meta`とLevel 2専用の無効化、export・manifest、文書）。Level 1再実行でORA・Level 2・motifの
  保存結果を消去するPhase 4挙動の変更（承認済み）も含む。ローカルの全体テストは184件成功、9件は既知のPyDESeq2
  API不一致（Phase 5起因ではない）。陰性対照は固定seed 0で期待どおり（調整なし）。Level 3/motif、新規ネットワーク通信・
  依存関係、RNA-only workflowの変更はない。
- **Phase 5 CI status:** 実装commit `dabbb32` のrun `35518519244` は、Ubuntu 3.11/3.12とWindows 3.11が成功、
  **Windows 3.12が失敗**した。失敗時のログはGitHubへのサインインが必要で閲覧できず、失敗したテストと原因は未確認のまま。
  同runの所要時間は従来の約8分から33〜57分に増えており（追加したAppTestが遅い）、AppTestの既定タイムアウト60秒を超えた
  疑いがあるが、確認していない。是正commit `9f4142d`（AppTestのタイムアウト300秒、Level 1のボタン実行を1回にして
  約4割短縮、監査役Aの指摘の是正）のrun `35522031618` は4環境すべて成功（22.5〜36.8分）。**残る不確実性:**
  `dabbb32`の失敗の原因は不明で、成功は1回分の標本である。300秒に広げたタイムアウトは本当のハングを隠し得る。
  **追記（2026-09-21）:** コードが`9f4142d`と同一の文書のみのcommit `cd0a2a4`（run `35524297161`）でも、Windows/3.12だけが
  54分で失敗した（他の3環境は成功）。同じコードは`9f4142d`（28分）、`d1f7a9d`（41.5分）、`5ea922a`（36分）では成功している。
  したがって失敗はコードの変更に起因しない断続的なもの（Windows/3.12で約5回中2回）で、失敗時の所要時間が成功時より
  長い点は時間切れの疑いと整合するが、ログ（サインインが必要）を見られないため原因は未確認のまま。
  **追記2（2026-09-21、Phase 6のcommitでの再発）:** Phase 6ステップ2のcommit `b1bfd94`（run `35526734030`）でも
  Windows/3.12だけが45分で失敗した（「Run baseline tests」のステップ）。同じコードを含む後続のPhase 6 commit
  （`ca070cd`、`80f1038`、`15a84ab`）と`9f04bda`は4環境とも成功した。Windows/3.12の失敗は、テスト追加後の約9回中3回
  （`dabbb32`、`cd0a2a4`、`b1bfd94`）で、いずれもコード起因でなく、失敗した回だけ所要時間が長い。計画書D16に従い、
  **原因を特定するまで次のステップ（ステップ6・7のpush以降）へ進まない。** 失敗したテスト名の確認（ログの閲覧）が必要で、
  私にはできない。ステップ6・7の実装は、ローカルで未コミットのまま保留している。
  次のいずれかで解消できる（必須ではない）: Windowsジョブの再実行を重ねて安定性を確認する、または`dabbb32`のログを
  サイン済みのUIで確認して失敗したテストを特定する。
- **Phase 5 completion audit:** 監査役A・Bとも、commit `9f4142d` に対する実装後監査でGO（2026-09-21）。
  Aは設計・科学的整合性・不変条件（I-1〜I-6）・決定D1〜D9への適合を確認し、B（実装・検証証拠）はテスト
  （Phase 5関連94件成功）、既存テストの弱体化がないこと、モジュール境界、CI証拠を確認した。Bは`dabbb32`の失敗を
  「原因不明の残余リスク」として明記したうえでGOとした。全体テストはローカルで184件成功、9件は既知のPyDESeq2 API不一致。
- **Phase 5 verification scope:** 検証は決定的な合成データ（仕込みTFと陰性対照、固定seed 0）で行った。実データでの
  検証ではなく、生物学的な妥当性を示すものではない。
- **OPEN QUESTIONS（ユーザーへ、非ブロッカー）:** AGENTS.md I-1.5に、設計書§12.2の明確化（Level 2の背景遺伝子の定義）への
  参照を1行追記するか。監査役Cは不変条件本文を編集できない。「追記しない」場合は設計書§12.2の注記とA・BのGOが正となる。
  残存事項: DAR contrastのラベルは利用者入力で、入力誤りは検出できない（未指定・不一致は実行を拒否する）。ORA結果CSVは
  同一class再実行で最新に置き換わる（履歴は追記）。
- **Phase 5→6 transition audit（2026-09-21）:** 監査役A・Bとも、Phase 6の**計画のみGO**、実装はNO-GO
  （Aは論点20件、Bは質問8件と、別ブロック`tf_level3`・AppTest少数化・合成HOMER風fixtureの推奨を提示）。
  監査役Cが全論点を決定し、`docs/phase6_implementation_plan.md`に記録した。Cが決定せず残したもの: AGENTS.md
  不変条件本文の編集（ユーザー）、実際のHOMER出力・公式仕様との突合（Phase 7）、`dabbb32`のWindows 3.12失敗の原因特定。
- **Phase 6 gate（通過、2026-09-21）:** 監査役A・Bが`docs/phase6_implementation_plan.md`（計画レビュー後の§7を含む）にGOを
  発行し、監査役Cが着手を決定した。両監査役は、D14（`tests/test_tf_integration_ui.py`のLevel 3不在を確認していた2つの
  アサーションの置換）が「有効なテストの弱体化」に当たらないことを明示的に確認した（Level 3が実装されると事実でなくなるため）。
  CIの事実: run `35522031618`（`9f4142d`）は4ジョブすべて成功。`cd0a2a4`以降の文書のみのcommitのCIは実行中で、結果は
  確認でき次第ここへ追記する（文書以外が原因の失敗なら、ステップ1の前にCへ差し戻す）。`dabbb32`のWindows/3.12の失敗は
  原因不明の残余リスクのまま（緩和策: AppTestは3件以内、CIチェックポイントでWindows/3.12を再実行して記録する）。
- **Phase 6 implementation status（着手時の記録）:** 計画書§5のステップ1〜8（§7の改訂反映済み）の順に進める。完了は、実装後監査で
  監査役A・Bの両GO（コード・テスト・export・provenance・CI）を得るまで宣言しない。HOMERのパーサは実際の出力に対して
  未検証（ヘッダーの綴りは記憶に基づく）で、実データでの検証はPhase 7に送る。
- **Phase 6 progress:** ステップ1（peak集合・BED・コマンド文・README・bundle: `brim_motif_import.py`、
  `tests/motif_support.py`、`tests/test_motif_import.py` 18件）を実装した。既存の`export_peaks_as_bed`は無変更で、
  既存テストは変更していない。
  ステップ2（HOMER・汎用CSV/TSVの読込みと検証）とステップ3（TFシンボル正規化、peak集合への紐付け、Level 2表との結合、
  `tf_level3`ブロックとexportファイルの構築）も実装した（`tests/test_motif_import.py` 58件）。
  ステップ4（`invalidate_tf_level2_results`がmotif状態と`tf_level3`をインラインで消去、`reset_motif_results`と
  `_current_motif_state`の追加。既存テストは無変更で通る）も実装した（`tests/test_motif_import_ui.py`）。
  ステップ5（UI）も実装した: Level 3ブロック（BED準備・ZIPダウンロード・コマンド表示・結果import・motif列・
  バッジ・未照合一覧・限界）、Level 2表へのmotif列の結合、ステージ表示の更新。計画書D14の2つのアサーション
  （`tests/test_tf_integration_ui.py`の244・393行）を「Level 2の後」を含む新しい文言の確認へ置換し、Level 2の前に
  Level 3が描画されないことの確認を2つ追加した（他の既存テストは無変更で通る）。AppTestは2件（上限3件）。
  ステップ6（export・manifestの`tf_level3`: 現在のLevel 2とpeak集合が一致するときだけ、現在の状態から再構築して出力。
  保存済みのコピーは出力しない）とステップ7（設計書§12.4・§14.3、ARCHITECTURE、README、CHANGELOG、
  `docs/motif_analysis_guide.md`）も実装した。AppTestは3件（上限どおり）。
- **Phase 6 Step 8の履歴:** commit `60f7702`の4環境CI結果確認、実際のアップロード経路の手動確認（CIではない手動確認として
  記録）、監査役A・Bの実装後最終監査。ステップ3後のCIチェックポイント1の結果は確認でき次第記録する。
  **追記（2026-11-28）:** `60f7702` run `36985944465`は4環境成功。最新`7e79070` run `36986513623`はWindows 3.12のみ失敗し、ユーザー提供ログで`test_ora_export_keeps_each_same_class_execution_with_its_class_name`のAppTest 60秒タイムアウト（1 failed、282 passed）と確認。遅延・ハングの根本原因は未確定。監査役Cは既存の重いUIテストと同じ300秒への局所変更を決定（詳細はPhase 6計画D16）。CIとWindows再実行、手動アップロード確認、A/B最終監査は未完了。
  timeout変更後のローカル関連テスト（integration UI/enrichment、multiomics、TF integration UI/core、motif UI/core）は169件成功（Python 3.9）。
  **CI確認（2026-11-28）:** commit `76cca5e`、run `46176993508`の初回はUbuntu/Windows × Python 3.11/3.12の4環境すべて成功。ユーザーがWindows/Python 3.12のみ再実行し、attempt 2も成功（32分17秒）。60秒超過の根本原因が解明されたことを意味せず、以前の他runの失敗原因も未確認。残りは人工サンプルとmotifの実アップロード経路の手動確認、監査役A・Bの実装後最終監査。
  **手動確認（2026-11-28、CIとは別）:** Windows・Python 3.12環境の実画面で人工RNA 12サンプルのDEG（treat a vs control）、対応人工ATAC count 60 peakのDAR、Mouse/mm10・人工user mapping、共有60遺伝子のLevel 1と`discordant_open_down`のLevel 2を確認。実ファイル選択から人工汎用CSV（Gata3 padj 0.01、Nfkb1 padj 0.04）をopeningとしてimportし、2件matchedと別背景警告を確認。閾値・mm10はテスト上の仮定であり、外部ツールを実行した結果ではない（`synthetic test only`と記録）。HOMER実出力や生物学的妥当性は未検証。監査役A・B最終GO、Cは残余事項を明記してPhase 6完了と判断。
  **追記（2026-10-02）:** ステップ6・7と監査是正を含むローカル全体テストは270件成功。9件の失敗は既知の
  PyDESeq2 API不一致（`DeseqDataSet`が`design=`を受けない）で、今回の変更に触れないRNA/DAR実エンジン経路で発生した。
  motif関連83件は全件成功。監査役A・Bはcommit/CI前の再監査でGO。Phase 6の完了判定はpush後のCI・実アップロード経路の
  手動確認・A/Bの最終監査まで保留する。
  **追記（2026-10-02、Step 8）:** commit `0202941` のGitHub Actions run `36952839385` は、
  Ubuntu/Windows × Python 3.11/3.12 の4環境すべて成功した（Windows 3.12を含む）。ローカルでは
  `tests/test_motif_import.py` と `tests/test_motif_import_ui.py` の83件が成功した。既存の要件だけを
  `.venv` に導入した通常のStreamlit実行環境で、トップページと `/_stcore/health` はいずれも200を返した。
  一方、実行環境が公開する埋め込みブラウザはローカルサーバーから隔離され、PC上のEdgeも自動操作対象として
  公開されないため、実際のファイルアップロード経路の手動確認は未実施である。これはCI/AppTestとは別の
  必須確認として残す。
  **追記（2026-10-02、サンプルデータのDEG停止修正）:** 同梱RNAサンプルに重複した遺伝子シンボル
  （`Flg`、`Ocln`）があり、サンプル読込だけが既存の重複行合算処理を通らなかったため、DEG実行時に
  `cannot reindex on an axis with duplicate labels` が発生した。サンプル読込にも同じ合算処理を適用し、
  合算件数を画面とRNA provenanceに記録するよう修正した。重複行を削除せず、同一シンボルのcountを合算する。
  実サンプル読込後のAnalyze操作を含む回帰テストを追加し、関連テスト17件が成功した。
  Bulk RNAの12サンプル・3群に対応する人工ATAC count/metadata/peak-gene mappingも追加し、
  ATAC関連46件のテストが成功した。新規データは操作確認用で、生物学的妥当性を示さない。
  Windows/3.12ジョブの再実行にはGitHubへのサインインが必要で、私はできない。新しいpushごとのrunを標本として記録する。
- **Phase 6時点の範囲外（履歴）:** 計画書§1で範囲外としたもの（複数ツールの併存、TF別名・family辞書、motifの
  `n_axes_supported`への算入、de novo結果の取込み、HOMER以外の専用パーサ、サンプルのmotif結果ファイル）。不変条件I-1〜I-6の
  変更、新規のネットワーク通信・依存関係・外部プロセスの実行、RNA-only workflowの変更（I-6.1）、Level 2の契約
  （`tf_candidates.csv`、`tf_level2`、`n_axes_*`）の変更、計画書D14の2つのアサーション以外の既存テストの変更・削除。

各タスクは現在Phaseの範囲のみを実装する。将来Phaseの機能を先取りしない。
Phaseを進めるときはこのファイルの「現在Phase」を更新する。
ただし、GitHub ActionsのUbuntu/Windows × Python 3.11/3.12の4環境すべてで
CI成功を確認するまでは、Phase 1の実装に着手しない。

---

## Phase 0: 安全な土台

**状態:** 完了（2026-09-04）

**作業**
- 現在版をバックアップ／tag化（v1.1.0）
- Git repositoryを準備
- OSI承認LICENSEを追加
- README.md、CHANGELOG.md、CONTRIBUTING.md を追加
- AGENTS.md、PLAN.md、ARCHITECTURE.md を配置
- 現在のテストを全件成功させる
- CIを設定する

**完了条件**
ATAC追加前のbaseline testが再現可能。

**このPhaseで触らないもの**
`Bulk_RNAseq_Analyzer.py` の解析ロジック。ドキュメントとCIのみ。

---

## Phase 0.5: 既存コードの前提整備

**状態:** 完了 — PASS WITH ISSUES（2026-09-04、ユーザー承認）
**設計書参照:** §3.4, §16.1, §16.3

このPhaseをATAC実装より前に置く理由は、統合分類のロジックが `padj_is_na`
に依存するためである。後から追加すると分類実装の書き直しが発生する。

**作業**

1. `run_deg()` に NA フラグを追加
   ```python
   res["padj_is_na"] = res["padj"].isna()
   res["lfc_is_na"] = res["log2FoldChange"].isna()
   res["padj"] = res["padj"].fillna(1.0)
   res["log2FoldChange"] = res["log2FoldChange"].fillna(0.0)
   res["stat"] = res["stat"].fillna(0.0)
   ```
   既存のfillnaは維持する。下流の挙動を変えないこと。

2. `brim_provenance.py` を新規作成
   - `file_checksum(file_obj) -> str`
   - `collect_environment() -> dict`
   - `build_manifest(inputs, settings, counts, services) -> dict`
   - `render_manifest_markdown(manifest) -> str`

3. RNA単独解析のmanifest生成を `brim_provenance.py` 経由へ移行
   既存の `reproducibility_report.json` を置き換える。

4. 外部サービス使用の明示
   - `run_online_mapping()`（mygene.info）実行前に送信先と送信内容種別を表示
   - `get_string_network_img()`（string-db.org）も同様
   - manifest に `external_services_used` を記録

5. 回帰テスト
   - `test_provenance.py` を新規作成
   - 既存RNAテストが全件成功すること

**完了条件**
既存RNA機能の出力が意味的に変化せず、NA情報とmanifestが追加されている。

**Acceptance criteria**
- 既存の全テストがパスする
- `deg_results` に `padj_is_na` / `lfc_is_na` 列が存在する
- NA件数がmanifestに記録される
- RNA count matrix の SHA-256 がmanifestに含まれる
- 外部サービス使用時に画面表示があり、manifestに記録される

**初回実装記録（監査修正前）**
- 段階1の変更前DEG・JSON・ZIP fixtureを独立コミット`22ad00b`に保存してから実装。
- 監査項目1〜5（既存6列の数値互換性、NA4ケース、結果ありExport、共有manifestの
  単体・接続、結果ありUIと外部サービス記録）をすべて検証。Phase 2への繰り延べなし。
- `Provenance/manifest.json` / `Provenance/manifest.md`を既存ZIPに追加し、
  単独ダウンロードとの内容一致をテスト。旧JSON全項目の対応表はCHANGELOGに記載。
- Windows / Python 3.12で全37テスト成功。既存3テストは変更なし。
  人工小規模データでの既存PyDESeq2 dispersion fallback警告3件あり。
- AppTestで初期起動、英語・日本語の結果あり画面、単一／複数Studyの読み込みを確認。
  HTTP通信と静的画像変換はモック。GitHub Actionsの4環境実行は未確認。

**監査後の修正範囲**
- 指摘1: 実行された外部HTTP試行を、後続処理の結果によらずセッション履歴へ保持する。
  現在の入力に属する照会と全履歴を分離し、通信結果・入力採用結果・キャッシュを記録する。
  timeout、非200、不正応答、部分的mapping、単一／複数Studyの入力検証失敗をテストする。
- 指摘2: 固定seedの実DESeq2によるindependent filtering・全ゼロ行のNAを継続テストに追加する。
  補完前NAとの一致と、independent filtering無効時のpadj復帰を検証する。
- 既存37テストと変更前fixtureは弱めず、指摘1・2は別コミットとする。
- 下記の追加的な既存機能検証とInteraction経路の修正は、ユーザー指定によりPhase 2へ繰り延べる。
- 指摘1修正時点: Windows / Python 3.12で53テスト成功（既存37件＋異常系16件）。
  既存の小規模DESeq2入力に由来する警告3件。
- 指摘2修正後: 固定seedの実DESeq2テストを追加し、全54テスト成功。
  independent filteringを実際に発生させ、全ゼロ行のNAと併せて検証。
- 最小起動確認: 初期／結果ありAppTest、モックなしPNG生成、ローカルStreamlitサーバーの
  health応答200を確認。確認用サーバーは停止済み。実外部API通信と4環境CIは未確認。

**再監査後の完了承認と残存事項**
- コミット`7a5ae25`・`59b7794`の再監査はPASS WITH ISSUES。指摘1・2の解消を確認し、
  ユーザー承認によりPhase 0.5を完了とする。
- STRING応答判定、既存機能の結果あり検証、Interaction経路のNA対応はPhase 2で扱う。
- 実外部API・Windows portable配布物の動作確認はPhase 7の前提とする。
- Phase 0.5完了承認時点では4環境CI未確認だったため、Phase 1実装の着手条件として残した。
  その後commit `29f0814`のCI #1で4環境成功を確認し、下記のとおり条件を充足した。

---

## Phase 1: ATAC core

**状態:** 完了 — PASS（再監査、2026-09-19）
**設計書参照:** §7.1–7.3, §8.1–8.2, §9, §14.1

**実装着手条件**
- GitHub Actionsで`ubuntu-latest` / `windows-latest` × Python `3.11` / `3.12`の
  4環境すべてが成功していることを確認する。
- 対象コミットとActionsの実行結果を確認する。workflow定義の存在や、
  ローカルWindows / Python 3.12での成功だけでは、この条件を満たしたことにしない。
- 成功確認まではPhase 1の実装に着手しない。

**着手条件の充足記録**
- GitHub Actions `CI #1`、commit `29f0814`、所要3m58sで4環境すべて成功。
- 成功ジョブ: Ubuntu / Python 3.11、Ubuntu / Python 3.12、Windows / Python 3.11、
  Windows / Python 3.12。
- 実行結果: `https://github.com/mokimoki-22/bulk-rnaseq-analyzer-demo/actions`
- 条件を解除したのではなく充足したため、Phase 1へ着手する。

**作業**
- `brim_atac.py` を新規作成（Streamlit非依存）
- peak count matrix の読み込みと座標解析（index形式・3列形式）
- DAR推定（pydeseq2、正規化方式の選択）
- DAR schema validation
- gene/TSS reference の読み込み（hg38, mm10）
- promoter overlap mapping
- nearest TSS mapping
- unit tests（`test_atac.py`）
- sample data（両入力モード）

**完了条件**
StreamlitなしでATAC annotationが完結し、期待edgeと一致する。
両入力モードが同一の標準DARテーブルへ収束する。

**Acceptance criteria**
- `chr1:100200-100700` 形式と3列形式の両方を解析できる
- count matrix から DAR を推定できる
- n=1 で `InsufficientSampleError` を送出する
- n=2 で警告フラグを返す（例外ではない）
- padj の NA を保持し `padj_is_na` を立てる
- start/end逆転、負座標、非数値、padj範囲外を拒否する
- promoter overlap が strand を考慮する
- nearest TSS の tie で全遺伝子を保持する
- 一対多 mapping が保持される
- 最大距離外が unmapped になる

**決定事項（2026-09-06）**
- interval joinはpandas/NumPyで自前実装する。`bioframe`は依存に追加せず、
  実測で必要性が認められた場合に公開APIの内部実装として差し替え可能に保つ。
- gene annotationはGENCODEに固定する。
  HumanはRelease 48（GRCh38/hg38）、MouseはRelease M25（GRCm38/mm10）。
  実装時点の最新版へ自動追従せず、release更新は意図的な判断として別コミットにし、
  CHANGELOGへ記録する。`references/genome_annotations/manifest.json`にrelease、
  download URL、SHA-256、生成スクリプトを記録する。
- count matrixモードの既定候補はDESeq2 median-of-ratios。ただし暗黙適用せず、
  ユーザーの明示選択を必須としprovenanceへ記録する。Phase 2 UIでは選択肢の近くに、
  globalなaccessibility変化がある場合は偏りうる旨を1行で表示する。
- 事前フィルタは既定無効。チェックボックスを有効にした場合のみ適用し、
  初期閾値は「全サンプル合計count < 10」とする。閾値は編集可能にし、
  除外件数をPhase 2 UIとprovenanceの両方へ記録する。

**Phase 1実装・検証記録（2026-09-06）**
- `brim_atac.py`、固定GENCODE gene/TSS table、生成・benchmark script、両入力モードの
  sample data、`tests/test_atac.py`を追加した。Streamlit UIとsession stateは変更していない。
- 固定seedのhg38 benchmark（200,000 peaks、78,686 reference genes）で、promoter overlap
  1.129秒、nearest TSS 2.054秒、合計3.182秒。`scripts/benchmark_atac_mapping.py`で再現可能。
  現時点では性能上の差し替え条件に該当しないため、`bioframe`は追加しない。
- 既存54件を無変更で維持し、新規34件を加えた全88テストがWindows / Python 3.12で成功。
  既存の小規模RNA fixtureに由来するPyDESeq2警告3件と、環境のpytest cache権限警告1件あり。
- 実PyDESeq2でmedian-of-ratios、total reads in peaks、user-supplied size factorsの3経路、
  同梱120-peak sample、all-zero peakのNAフラグを確認。
- 新規dependencyなし。Phase 2 UIが共有manifestへ接続する際は、`run_dar()`が返す
  normalization、size factors、prefilter設定・除外件数を`settings.atac` / `counts.atac`へ記録する。

---

## Phase 2: ATAC UI

**状態:** 完了 — PASS（独立監査役A・BのGO、2026-09-20）
**設計書参照:** §6.1–6.2, §11.1, §15

**完了記録:** 最終実装commit `c747f2e` のGitHub Actions run `35479948941`で、
Ubuntu/Windows × Python 3.11/3.12の4環境すべて成功。監査役A・BがGOを確認した後、
Current development statusをPhase 3へ移行した。

**作業**
- `Multi-omics` タブを追加（既存7タブ→8タブ）
- `ATAC-seq` サブタブ
- 入力モード選択／column mapping／正規化選択
- validation summary（サンプル数警告を含む）
- annotation settings
- ATAC plot／table／download
- session state追加と `reset_atac_results()`
- UI tests

**Phase 0.5監査からの繰り延べ（ユーザー指定）**
- STRING応答判定の修正（Phase 0.5再監査で発見）。
  HTTP 200かつ空本文／不正画像の場合にmanifestの`lookup_outcome`が`success`となり、
  画面表示と一致しない。HTTP通信の成功と画像取得の成功を分けて記録し、
  空応答・不正画像のテストを追加する。
  既存STRING機能の応答判定の問題であり、Phase 0.5の変更によって生じた問題ではない。
- Meta解析・TF解析・Interaction Analysisの各機能の結果を揃えた検証。
  Phase 0.5監査の指摘3から繰り延べ済み。
  理由: Phase 0.5の範囲を超え、既存全機能のテスト整備に発散するため。
- Interaction Analysis経路のpadj/LFC補完をI-1.1に適合させる。
  Phase 0.5監査の※印。初回コミット由来の既存処理であり、Phase 0.5では変更しない。

**完了条件**
RNA入力なしでATAC単独解析が完了する。

**Acceptance criteria**
- 両入力モードでATAC単独解析が通る
- サンプル数警告が表示される
- ATAC入力変更で下流結果がクリアされる
- RNAのみを使う既存操作が変化していない
- 日本語・英語の主要UIが表示される

---

## Phase 3: Integration core（レベル1）

**状態:** 完了 — PASS（監査役A・BのGO、GitHub Actions 4環境成功、2026-09-20）
**設計書参照:** §8.3–8.4, §10, §14.2

**作業**
- `brim_multiomics.py` を新規作成（Streamlit非依存）
- compatibility check
- edge classification（`rna_not_tested` / `atac_not_tested` を含む）
- gene summary（mixed accessibility の保持）
- thresholds
- unit tests（`test_multiomics.py`）
- 陰性対照テスト（§17.4）

**完了条件**
人工fixtureで全分類とmixed peakを正しく処理し、陰性対照でスコアが低下する。

**Acceptance criteria**
- 全分類を生成する
- `padj_is_na` の遺伝子が `atac_only` へ混入しない
- contrast逆向き・species不一致を拒否する
- mixed を単一方向へ潰さない
- 元edgeが失われない
- 同じ入力と設定から同じ出力を得る
- peak–gene対応をシャッフルすると concordant/discordant 比が偶然水準に近づく
- RNAラベルをシャッフルすると分類の偏りが消失する

---

**実装・検証記録（2026-09-20）**
- `brim_multiomics.py` を追加し、明示gene ID契約、compatibility check、独立閾値による
  edge分類、`both_not_tested`、gene summary、RNA-only gene、fixed-seed陰性対照を実装。
- `Bulk_RNAseq_Analyzer.py`のRNA入力・contrast・threshold resetからintegration stateを
  無効化し、ATAC入力を保持する回帰テストを追加。
- `tests/test_multiomics.py` 6件成功。GitHub Actions run `35482053565`は
  Ubuntu/Windows × Python 3.11/3.12の4環境すべて成功。

## Phase 4: Integration UI（レベル1）

**状態:** 完了（2026-09-20）— CI成功（run `35507389636`、`d2674ec`、4環境）、監査役A・Bとも再監査でGO
**設計書参照:** §6.3, §11.2, §16.2

**作業**
- `Integration` サブタブ（ATAC結果とRNA結果が揃った場合のみ表示）
- compatibility check 表示
- quadrant plot
- evidence table（edge単位／gene単位）
- class filter
- class別 KEGG／GO enrichment
- discordant群の可視性確保（下部に埋もれさせない）
- export／provenance
- UI tests

**完了条件**
BRIM sample RNAとsample ATACから一連の解析・出力が完了する。

**Acceptance criteria**
- RNA結果がない場合 Integration サブタブが表示されない
- genome build不一致・contrast方向不一致を表示する
- ATAC変更時に古い統合結果が消える
- Export に必要ファイルが含まれる

---

## Phase 5: TF候補推定（レベル2）

**状態:** 完了（2026-09-21）— 監査役A・Bが実装後監査でGO（commit `9f4142d`、run `35522031618` の4環境CI成功）。
合成データでの検証であり、生物学的検証ではない。`dabbb32`のWindows 3.12のCI失敗は原因不明の残余リスクとして記録。
**設計書参照:** §6.4, §8.5, §12.1–12.3, §14.3

**作業**
- `brim_tf_integration.py` を新規作成（Streamlit非依存）
- 背景（universe）の構築：mapped かつ tested 遺伝子
- 標的濃縮（Fisher正確検定 + BH補正）
- TF発現の結合（`deg_results` から）
- TF activity の結合（既存 `tf_collectri` / `tf_dorothea` から）
- 3軸テーブル（motif列は未実行として空欄表示）
- 段階開示UI（レベル1実行後にボタンが出る）
- unit tests（`test_tf_integration.py`）

**完了条件**
文書化した合成の陽性・陰性対照ペア（`tests/tf_support.py`、固定seed。詳細は`docs/phase5_implementation_plan.md`§5.6）で、
仕込みTFが候補として得られ、陰性対照では（この固定seedで）`padj ≤ 0.05`のTFが0個であり、背景と多重検定の扱いが結果に
明記される。実データでの検証ではなく、生物学的な妥当性を示すものではない。

**Acceptance criteria**
- Fisher検定が既知の分割表で正しい値を返す
- 背景が mapped かつ tested に限定される
- 背景の定義と件数が画面に表示される
- 遺伝子集合が20未満のとき警告フラグが立つ
- BH補正が適用される
- 3軸が単一スコアへ合成されていない
- レベル1未実行時にレベル2ボタンが出ない
- レベル2の限界（翻訳後修飾TF、DBバイアス）が画面に明示される

---

## Phase 6: motif統合（レベル3）

**状態:** 完了（2026-11-28、A・B最終GO、C判断、`76cca5e`の4環境CIとWindows 3.12再実行成功、人工データの手動UI確認済み）。計画は`docs/phase6_implementation_plan.md`
（A・B GO、Cが着手決定）。ステップ1〜7を実装した。合成データでの検証であり、HOMER見出しの認識規則は実際の出力では
未検証（Phase 7）。
**設計書参照:** §7.6, §12.4, §14.3

**作業**
- BED書き出し（`opened_peaks`, `closed_peaks`, `all_peaks_background`）
- `motif_analysis_README.txt` の生成
- 実行コマンドの提示（genome build を設定から自動補完）
- motif結果のインポートとTFシンボル正規化
- 3軸テーブルへの結合
- motif出典の記録（ツール、版、database、閾値、背景）
- unit tests
- `docs/motif_analysis_guide.md`

**完了条件**
文書化した合成データ（`tests/motif_support.py`）で、HOMER風の結果を読み込み、motif列が埋まる。出典と解析条件がmanifestに
残る。実際のツール出力・実データでの検証ではなく、生物学的な妥当性を示すものではない。

**Acceptance criteria**
- BED出力が閾値どおりのpeakを含む
- opening/closing が別ファイルに分離される
- HOMER複合名（`Stat3(Stat)/mES-...`）からシンボルを抽出できる
- 照合できなかったmotifの件数と一覧が表示される
- opening/closing が `peak_set` 列で区別される
- motif未実行時に該当列がNAとなり他軸が影響を受けない
- 入力閾値が現在のBRIM設定と食い違う場合に警告する

---

## Phase 7: 検証と公開

**状態:** ユーザー指定GSE157359の事前確認中。少数検体対応は実装・関連テスト済み。正式実データ解析・公開は未完了。GSE167488は過去の候補調査として保持。
**設計書参照:** §17.3, §21

**前提（Phase 0.5再監査からの残存事項）**
- 実外部API（mygene.info / string-db.org）での動作確認。
- Windows portable配布物の動作確認。
  いずれも現時点では未確認。モックによるHTTPテストや開発環境での起動確認だけで、
  確認済みとして扱わない。

**作業**
- 公開paired datasetによるcase study
  - Corces et al. 2016 造血（GSE74912）— CI用軽量fixture
  - ENCODE cell line — パイプライン統一済み対照
  - TCGA ATAC atlas — peak–gene linking の照合
- 既存手法／単純nearest-geneとの比較
- wet-lab researcherによる操作確認
- installation guide と tutorial
- `CITATION.cff`
- GitHub release
- DOI対応

**完了条件**
第三者がREADMEのみで同じ結果を再現できる。

---

## Phase順序を変更してはいけない理由

- **Phase 0.5 は Phase 3 より前**：分類ロジックが `padj_is_na` に依存する
- **Phase 5・6 は Phase 7 より前**：TF軸がないと Statement of Need が成立しない
  （設計書§21.2）。レベル2の3軸はいずれもRNA由来であり、レベル3を含めて初めて
  ATACを入れた見返りが出力に現れる
