# Changelog

このプロジェクトは[Keep a Changelog](https://keepachangelog.com/ja/1.1.0/)の形式を
参考に記録します。

## [Unreleased]

### Added

- 統合サブタブのgene-summary quadrantを4色の四象限図に作り直した（右上=RNA増加・ATAC増加、右下=RNA増加・ATAC減少、
  左上=RNA減少・ATAC増加、左下=RNA減少・ATAC減少）。軸はlog2のまま目盛りを倍（×1/2、×1、×2）で表示し、
  testとreferenceの向きを軸名に示す。破線は選択中のlog2FC閾値で、両方を超える点を濃く、他を薄く描く
  （「閾値を超えた遺伝子だけ表示」で絞り込める）。各象限に遺伝子数を表示し、ホバーにRNAとATACの倍率、RNAのpadj、
  検定済みpeak数、代表peakを出す。象限は2つのlog2FCの符号だけで決め、p値は使わず結合せず、片方が未検定の遺伝子は
  描かない。計算は`brim_quadrant.py`（Streamlit非依存）。RNAとATACは正規化が別なので倍率の大きさは直接比べられない。
- 図を1ファイルのHTMLとして保存するボタンを追加（四象限図、Volcano、MA、Heatmap、Gene Plot、KEGG、GO、GSEA、TF図、
  ATAC DAR図）。plotly.jsを内蔵するためネット接続なしでブラウザで開き、ホバーや拡大が使える。図の数値が含まれる。
  新規ネットワーク通信なし（`brim_figure_export.py`）。
- ATACタブに「遺伝子セットのaccessibility検定（探索的）」を追加。各群2サンプルのように個々のpeakが有意にならない設計で、遺伝子セット全体の近傍peakのlog2倍率変化の平均が、ランダムに選んだ同数の遺伝子セットから外れているかを並べ替え検定する（両側の経験的p値、集合間にBenjamini–Hochberg）。2群のリード深度の違いが残す強度依存の傾きを、強度の近いpeakの中央値を引いて取り除く選択肢つき（baseMeanがあるDAR表のみ）。遺伝子セットは同梱KEGG、貼り付けた遺伝子リスト、GMTファイル。背景遺伝子の定義と大きさ、除外した数、設定、入力のダイジェストを画面・`ATAC/gene_set_test_summary.json`・manifestに記録し、ATAC結果やpeak対応が変わると結果を捨てる。peak単位のpadj・RNAのpadjとは結合しない。実装は `brim_atac_sets.py`（Streamlit非依存）、設計は `docs/atac_gene_set_test_design_20261210.md`。新規ネットワーク通信・依存関係なし。p値は、遺伝子が交換可能なときだけ名目どおりで、peak数の違う集合や近接遺伝子の集合では小さすぎることも大きすぎることもある（注意書きと設計メモに合成試算を記録）。padjはその実行で検定した集合のみが対象で、p値の下限（回数に依存）も画面に示す。強度依存の補正は、深度による見かけの傾きと、ゲノム全体でpeakの強さに沿って動く本当の変化を区別できずに両方を取り除く（注意書きに記載）。
- ATAC結果に「peak単位の検定の点検（p値の分布）」を追加。変化の無いpeakのp値が一様なら0.5未満の割合は半分程度以上になることを使い、p値が1の側に偏っている（検定が保守的で、本当の変化を見逃している可能性）ときに警告する。原因（分散の過大推定、低カウント、片側・閾値つきの検定など）は区別できない。p値は変更しない。Exportに `ATAC/pvalue_check.json`。実装は `brim_atac_diagnostics.py`。
- ATAC結果に「bigWigファイルのシグナル表示」を追加。遺伝子（対応付けたpeakの範囲）または領域を指定し、サンプルごとのカバレッジを同じ縦軸で並べ、下にDARのpeakを描く。bigWigは純Python（struct・zlib・NumPy）で、描画のために読むのは指定した窓だけ（索引経由）。記録のため、ファイルごとにSHA-256を1回、全体を読んで計算する。新しい依存関係・ネットワーク通信なし。ファイルは信頼できない入力として検査（オフセット・サイズの検証、展開の上限、索引のループ検出）。記録の無い塩基は0で、窓ごとのカバー率を表示。スケール補正は既定でゲノム全体の信号合計をそろえる（DAR検定のsize factorではない）。統計は行わない。Exportに `ATAC/locus_tracks.csv`・`locus_track_peaks.csv`・`locus_tracks_summary.json`（ファイルのSHA-256つき）。
- 統合サブタブの証拠表（遺伝子単位・edge単位）に、遺伝子リストでの絞り込み（大文字小文字を区別せず、指定した遺伝子のpeakはすべて表示）と表のダウンロードを追加。レベル1の分類・Exportの内容は変更なし。
- TF Activityの結果に「群の差」タブを追加。DEG解析で選んだ2群について、サンプルごとの活性スコアの平均の差
  （test − reference）が大きい順に上位20件の図と全TFの表・CSVを表示する。統計検定は行わずp値は出さない。
  どちらかの群が3サンプル未満の場合は注意を表示する。
- Bulk RNAサンプルと同じ12サンプル・3群を使う人工ATAC peak counts、metadata、
  peak-gene mappingを追加し、RNA–ATACマルチオミクス機能を試せるようにした。
- Phase 6: Integrationサブタブにレベル3（motif取り込み）を追加。BRIMはmotifをスキャンせず外部ツールを実行しない。
  opening/closing/背景（検定済みの全peak）のBEDとREADMEの書き出し、genome build（hg38/mm10）に応じたコマンドの表示、
  HOMER `knownResults.txt`または汎用CSV/TSVの取り込み（ツールが報告した値をそのまま読み、再計算しない）、TFシンボルの
  照合（大文字小文字を無視、ヘテロダイマーは成分に分割、未照合は一覧）、レベル2の表へのmotif列の結合（支持軸数には
  算入しない）、閾値の食い違い・別の背景のバッジと警告を実装。peak集合が変わると取り込んだ結果を消去する。Exportに
  `MotifAnalysis/`、`Integration/motif_*`、`tf_candidates_with_motif.csv`、manifestの`tf_level3`を追加
  （`tf_candidates.csv`は変更しない）。新規ネットワーク通信・依存関係なし。テストは決定的な合成データで行い、
  **HOMERの見出しの認識規則は実際の出力では未検証**で、生物学的検証ではない。手順は`docs/motif_analysis_guide.md`。
- Phase 5: Integrationサブタブにレベル2（TF候補）を追加。同梱CollecTRIの標的濃縮（Fisher正確検定の片側、BH補正は
  選択した遺伝子集合内）、TF発現、TF activityを別々の列で表示し、motif列は「未実行」。背景遺伝子はORAと同一で、定義と
  件数を表示・記録する。`Integration/tf_candidates.csv`・`tf_summary.json`とmanifestの`tf_level2`を出力する。
  TF Activity実行時の条件を`tf_collectri_meta`に記録し、古いLevel 2結果は描画時・export時に検出して消去する。
  新規ネットワーク通信・依存関係なし。テストは決定的な合成データ（仕込みTF、陰性対照）で行い、実データでの生物学的検証ではない。
- Phase 3/4: `Multi-omics`内に`Integration`サブタブを追加。RNA/ATACの構造化contrast
  （reference/test）が一致しない、または未指定の場合は実行しない。gene-summary quadrantと
  除外理由、evidence table（gene/edge単位）、class別ローカルORA（Human GO/KEGG、
  Mouse KEGG。Mouse GOは未対応として明示）、ORA実行履歴（同一classの再実行も追記保持）、
  ORA背景遺伝子の定義・件数の表示、共有manifest/ZIPへのIntegration provenance出力を実装。
  Level 2/3（TF/motif）は含まない。
- Phase 1: Streamlit非依存の`brim_atac.py`を追加。peak count matrixの2座標形式、
  解析済みDARのschema/alias検証、PyDESeq2によるDAR推定、NAフラグ、strand-aware
  promoter overlap、nearest-TSS tie、一対多edge、QC/BED helperを実装。
- GENCODE Human Release 48（GRCh38.p14）とMouse Release M25（GRCm38.p6）から生成した
  固定gene/TSS gzip TSV、manifest、再生成スクリプトを追加。release更新は参照データと
  manifestの専用コミットで行い、本CHANGELOGへ記録する運用とした。
- ATACのcount matrix / metadata / 解析済みDAR sample dataとPhase 1 unit testsを追加。
- GitHub ActionsによるWindows/Ubuntu、Python 3.11/3.12のbaseline CI
- 既存RNA workflowの回帰基準テスト
- Phase 0.5: `run_deg()`が補完前のNAを`padj_is_na` / `lfc_is_na`として保持。
  既存6列の計算、padj/LFC/statの補完と並べ替えは維持。
- Streamlit非依存の`brim_provenance.py`を追加し、RNA Exportを共有manifest生成器へ移行。
  `Provenance/manifest.json`と`Provenance/manifest.md`を既存ZIPへ追加。
  単独ダウンロードはZIP内と同一内容。既存CSV・notebookのパスは維持。
- 元のアップロードファイル名・SHA-256、出力count matrixのSHA-256、サンプル数、
  NAフラグ件数、現在のcontrast、ID変換の方法・対応率、環境・package版を記録。
- mygene.info / string-db.orgの送信先とデータ種別を実行前に表示。
  明示操作による照会を`services.external_services_used`と`services.events`へ記録。
  既存キャッシュは維持し、照会記録は新規通信の有無を断定しない。
- 変更前コード`16450fa`のDEG・JSON・ZIPを`22ad00b`で先に記録。
  実PyDESeq2の数値互換性、4種類のNA、Export内容、共有生成器接続、結果ありUI、
  外部サービス操作のテストを追加。監査項目1〜5の繰り延べなし。

### Changed

- 有意性の規則を全域で「padj < 閾値 かつ |log2FC| >= 閾値」に統一（RNA画面は以前 |log2FC| > 閾値、統合・ATAC・TF・motifは padj <= 閾値 だったため、境界値の遺伝子・peakの判定が変わる。log2FC = 0 は方向を持たない）。VSTを実VSTにした（以前は常にlog1p(CPM)へフォールバックしVSTと表示）。Top-Nヒートマップは有意DEGのみ。Exportに `0.3_RNA_Sample_Conditions.csv` と `ATAC/sample_conditions.csv` を追加し、ZIP内CSVの改行をLFに固定。
- 入力: HTSeq/STARの集計行、featureCountsのコメント行・注釈列、Excelの末尾空列・空行を除外または無視して通知。区切り文字をヘッダーから判別。ATACのピークIDは `chr1-100-200`・`chr1_100_200` も受理。
- 検証: 合成データの真値に対する感度・偽陽性率の測定（`docs/validation_report.md`、`tests/test_validation_synthetic.py`）を追加。
- 修正: RNA countの列合計が int64 で桁あふれして誤った正規化のまま受理される問題（値・列合計が2**53超は拒否）。UpSet が同一所属の遺伝子で例外になる問題、ORA重なり0件・GSEA全スコア同一・火山プロット空のときの誤エラー／空表示。
- 修正: ATACの注釈設定（種・ビルド・窓幅）がATAC結果のリセットで既定値に戻る問題、結果を捨てた後も解析ログに残るKEGG/GO/TF/Deconvolutionの行、前データの遺伝子長の再利用、統合quadrantの除外集計の漏れ、peakが少ないときのDARの警告、HOMERの列不足の行の拒否、各種メッセージの具体化。
- 修正: ユーザーのpeak–gene mappingの重複行を1 edgeに、motif BEDのファイル名の桁数、ノートブックの見出し・リンクになる文字列の無効化、統合ノートブックのJSONをコードブロック化。
- 変更: すべてのCSV書き出しにUTF-8 BOMを付与（日本語Excelでの文字化け防止）。表計算で式と解釈される名前（`=` `+` `@` 等で始まる）は先頭にアポストロフィを付けて書き出す。`docs/data_intake_checklist.md` を追加。
- 追加: Single Studyの読み込みに「小数のカウントを整数に丸める」オプション（Salmon/RSEMの推定カウント向け、既定オフ）。`gene_name` 等の注釈列を無視。アップロード上限を1000MBに引き上げ。

- 同梱RNAサンプルのQC PCAで重複遺伝子名を許容し、サンプル読込では既存のcount合算規則を適用して
  DEGの重複ラベルエラーを解消。合算件数は画面とprovenanceへ記録する。
- Phase 4のIntegrationでLevel 1を再実行すると、ORA・レベル2・motifの保存結果も消去される（以前は再実行後もORA結果が
  残り、ORA履歴だけが空になっていた不整合の修正）。ORAの計算・export名は変更していない。
- Fixed the pinned GENCODE generation-script checksum check on Windows.  The
  script is now checked out with LF line endings through `.gitattributes`,
  because the manifest records a byte-level SHA-256.  Ubuntu already checked
  out LF and passed; Windows otherwise materialized CRLF and therefore produced
  a different digest even though the script source and generated `.tsv.gz`
  files were unchanged.
- ATAC count matrix正規化は明示選択とし、DESeq2 median-of-ratiosを既定候補、
  事前フィルタは既定無効（有効時の初期候補は全サンプル合計count 10未満）とした。
- interval joinは依存を追加せずpandas/NumPyで実装。20万peakの性能要件またはinterval
  semanticsの維持に失敗した場合のみ、公開APIを保ったまま`bioframe`を再検討する。
- Phase 0.5監査・指摘2: seed `20260904`の3,005遺伝子×6サンプルで、実DESeq2の
  independent filteringと全ゼロ行のNAを検証する継続テストを追加。
  補完前NAとフラグの一致、filtering無効時のpadj復帰、共有manifestのNA件数を確認する。
  既存のNA4ケースのモックテストは維持。
- Phase 0.5監査・指摘1: 入力検証に失敗してもmygene.infoの照会記録を破棄しない。
  単一／複数Studyとも全HTTP試行を呼び出し前に登録し、失敗・部分成功・キャッシュを区別。
  `services.events`は現在の入力、追加の`services.external_service_events`はセッション全履歴。
  `external_services_used`は現在の入力に属する成功／部分成功照会のサービス名とする。
  timeout・非200・不正応答・部分的mapping・入力検証失敗の回帰テストを追加。
- 監査で追加指摘されたMeta／TF／Interactionの結果あり検証と、既存InteractionのNA対応は
  ユーザー指定によりPhase 2へ繰り延べ（PLAN参照）。既存37テスト・段階1fixtureは変更しない。
- MIT著作権者を当面「Motoki Morita」とする。公開前に所属機関の知財ポリシーを確認して確定する。
- 旧`reproducibility_report.json`の情報は以下へ移行（日時はExport生成時刻であり固定値ではない）。

| 旧項目 | 新manifest内の対応先 |
|---|---|
| `timestamp` | `environment.timestamp`（UTC offset付き）および`environment.timezone` |
| `app_version` | `environment.app_version` |
| `species` | `settings.species` |
| `deg_parameters.lfc_threshold` | `settings.rna.lfc_threshold` |
| `deg_parameters.padj_threshold` | `settings.rna.padj_threshold` |
| `deg_parameters.normalization` | `settings.rna.normalization` |
| `deg_parameters.low_count_filtering.enabled` | `settings.rna.low_count_filtering.enabled` |
| `deg_parameters.low_count_filtering.min_count` | `settings.rna.low_count_filtering.min_count` |
| `deg_parameters.low_count_filtering.min_samples` | `settings.rna.low_count_filtering.min_samples` |
| `contrasts`（解析履歴全体） | `settings.rna.analysis_log`（全レコードを保持） |

manifestのトップレベルは`environment / inputs / settings / counts / services`。
`inputs.atac`・`settings.atac`・`counts.atac`は未実行を示す`null`。
RNA UIではgenome buildを選択しないため`settings.genome_build`も`null`とし推測しない。
旧結果などNAフラグが存在しない場合、NA件数は`null`（不明）とし、padj=1から逆算しない。

### Fixed

- CSVの数式対策（`csv_safe`）が、pandasの`string`型の列と、索引名・Series名・MultiIndexのラベル・カテゴリ列も対象にした。`=`・`+`・`@`などで始まる名前があるときだけ出力が変わり、通常のファイルの出力は同じ。
- TF活性推定で、正規化にTPMを選んでいて遺伝子長がなくlog1p(CPM)に切り替わった場合に、対数変換がもう一度かかっていたのを修正。
  log1p・CPM・VSTと、遺伝子長があるTPMの結果は変わりません。

## [1.1.0] - 2026-09-04

### Baseline

- Bulk RNA-seq解析アプリとしての現行実装を初回Gitコミットおよび`v1.1.0`タグで固定
- RNA-seq / ATAC-seq統合機能の実装前設計を追加
