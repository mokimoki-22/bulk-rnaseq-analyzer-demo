# BRIM — Bulk RNA-seq Insight in Minutes

BRIMは、Streamlitで動作するBulk RNA-seq解析アプリです。カウント行列の読込み、QC、
PyDESeq2による差次的発現解析、可視化、経路濃縮解析、TF activity推定、ネットワーク表示、
デコンボリューション、出力を提供します。

v1.1.0をRNA-onlyの基準線として固定し、`PLAN.md`に定義されたPhase順で
RNA-seqとATAC-seqの統合機能を追加しています。Phase 1ではStreamlit非依存の
ATAC core（count matrix / 解析済みDARの標準化、DAR推定、GENCODE TSSを使う
promoter / nearest-TSS mapping）を提供します。UIはPhase 2で追加し、
RNA--ATAC統合（レベル1）はPhase 4で追加しました。

Phase 2では`Multi-omics`（日本語UI: マルチオミクス）内の`ATAC-seq`サブタブで、peak count matrixまたは解析済み
DAR tableを単独解析できます。検証サマリー、明示的なannotation設定、任意の
user-provided peak--gene mapping、unmapped peak表、DAR/annotationの記述的可視化を提供します。

Phase 4では`Multi-omics`内の`Integration`（日本語UI: 統合解析）サブタブで、RNAのDEGとATACのDARを遺伝子単位で
突き合わせます（レベル1）。RNAとATACのcontrast（reference/test）は明示指定が必須で、
未指定または不一致の場合は実行できません。ラベルは入力どおりに扱われるため、reference/testを
取り違えると増減が逆に解釈されますが、データからは検出できません。元のDAR表・DEGの比較方向を確認してください。
gene-summary quadrant（4色の四象限図、倍表示の軸、象限ごとの遺伝子数、ホバーで遺伝子名と倍率、除外理由の内訳つき）、
evidence table、class別のローカルORAを提供し、結果は共有manifestとExport ZIPへ記録されます。
出力は「一致（concordant）」「不一致（discordant）」などの記述であり、因果関係を示すものではありません。
RNAとATACのpadjは結合せず、ORAのpadjは新しい独立した検定です。
四象限図や各種の図は、「HTMLで保存」ボタンで1ファイルのHTMLとしても保存できます（ネット接続なしでブラウザで開け、ホバーや拡大が使えます。図の数値が含まれます）。

Phase 5では、同じ`Integration`サブタブにレベル2（TF候補）を追加しました。レベル1を実行した後、レベル1の遺伝子集合
（例: `concordant_activation`、または`concordant_all`・`discordant_all`）を選んで実行します。同梱のCollecTRIだけを使い、
新規のネットワーク通信はありません。表には次の3つの根拠を別々の列で示し、1つのスコアには合成しません。

- 標的濃縮: 選択した遺伝子集合にTFの既知標的が偏っているかのFisher正確検定（片側）。padjはBH補正で、選択した遺伝子集合の
  内側の、検定したTFのみが対象です。複数の遺伝子集合を見ることの多重性は補正していません。
- TF発現: RNAのDEG結果（padj、log2FC）。NAは「未検定」として表示し、有意でないとは扱いません。
- TF activity: TFタブで推定済みのスコアがある場合のみ。群間でスコアが完全に分離するかを示す記述的な規則で、p値は
  ありません（各群3サンプルでは、帰無のTFの約10%が通過します）。未実行の場合は「未実行」と表示します。

背景遺伝子は、ORAと同じく、RNAのpadjとlog2FCがともに検定済みで、検定済みATAC peakが1つ以上対応付いた遺伝子です
（字義どおりの「対応付き・RNA検定済み」の件数も併記します）。画面には背景の定義と件数、限界（核移行や翻訳後修飾で活性化する
TFは検出されにくいこと、DBの偏り、3つの根拠がいずれもRNA由来で独立ではないこと）を常に表示します。「支持軸数」は
並べ替えの補助で、統計量ではありません。候補は仮説であり、TFが遺伝子を制御することを示すものではありません。
motif列は、レベル3で外部ツールの結果を取り込むまでは「未実行」と表示されます。Level 1の結果を再実行したときは、ORAと
レベル2の結果（と、レベル3の状態）も消去されます（以前は再実行後もORA結果が残っていました）。結果はExportの
`Integration/tf_candidates.csv`、`tf_summary.json`とmanifestの`tf_level2`に記録されます。

レベル2のテストは、`tests/tf_support.py`の決定的な合成データ（仕込みTFを含むRNA+ATAC結果と、陰性対照）で行っています。
これはパイプラインの動作確認であり、生物学的な妥当性を示すものではありません。

Phase 6では、同じサブタブにレベル3（motif）を追加しました。BRIMはmotifのスキャンも外部ツールの実行もしません。レベル2の後に、
(1) 外部ツールに渡すBED（opening、closing、背景=検定済みの全peak）を書き出し、(2) BRIMの外で実行するコマンドを表示し
（genome buildがhg38またはmm10のとき）、(3) 得られた結果（HOMERの`knownResults.txt`、または列を選ぶCSV/TSV）を取り込みます。
取り込んだ結果は、レベル2の表に`motif_opening_*`・`motif_closing_*`の別の列として並びます。openingとclosingは別々に扱い、
レベル2の遺伝子集合とは自動では対応付けません。支持軸数にはmotifを数えず、motifのpadjはBRIMで補正・再計算・結合しません。
結果に無いTFは「結果に無い」であり、「濃縮なし」ではありません。閾値の食い違いや、BRIMの背景でない背景を使った結果には
バッジと警告が付きます。peak集合が変わる（ATACの結果・閾値・genome build・種の変更など）と、取り込んだ結果は消去されます。
結果はExportの`MotifAnalysis/`、`Integration/motif_*`、`tf_candidates_with_motif.csv`とmanifestの`tf_level3`に記録されます
（`tf_candidates.csv`は設計上`motif_status=not_run`のままです）。手順と限界は`docs/motif_analysis_guide.md`を参照してください。

レベル3のテストは、決定的な合成データ（DARの境界値、HOMER風の合成表）で行っています。**HOMERの`knownResults.txt`の見出しの
認識規則は、実際のツール出力では未検証**です（認識できない場合は分かりやすいエラーで止まります）。実データでの生物学的な検証では
なく、生物学的な妥当性を示すものではありません。

ORAの背景遺伝子は、RNAのpadjとlog2FCがともに検定済み（NAでない）で、検定済みATAC peakが
1つ以上対応付いた遺伝子です。有意でない遺伝子も含みます（全遺伝子でも、有意な遺伝子のみでもありません）。
背景の件数はUIと`Integration/ORA/history.json`に記録されます。ORAのgene setはローカル同梱のもので、
Human GO/KEGGとMouse KEGGを利用できます。Mouse GOは同梱ライブラリがヒト遺伝子シンボル用のため
未対応です。同じclassでORAを再実行しても、実行履歴は上書きされず追記されます
（結果CSVは最新の実行で置き換わります）。

user-provided mappingは、標準化済みDARの`peak_id`、または`chrom`/`start`/`end`列を受け付けます。
座標列を使う場合は0-based half-openか1-based closedを明示選択し、必要な変換はprovenanceに記録されます。

## 必要環境

- Python 3.11 または 3.12
- pip

依存関係は`requirements.txt`で管理します。

## 起動方法

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run Bulk_RNAseq_Analyzer.py
```

macOS/Linuxでは仮想環境を有効化した後、同じ`pip install`と`streamlit run`コマンドを
使用します。

## テスト

```powershell
python -m pytest -q
```

基準線テストは、既存モジュールのimport、人工count matrixに対する`run_deg()`、
Streamlit AppTestによるアプリ起動、および既存の主要タブ描画を確認します。
さらに、保存済みの変更前DEG・Exportとの互換性、NAフラグ、manifestの内容と
共有生成器への接続、結果ありUI、外部サービス操作を検証します。
HTTP通信と画像変換はテスト内でモックし、解析・JSON/ZIP生成は実コードを実行します。
ATAC coreのテストでは両入力形式、NA保持、3種類の明示的な正規化、座標変換、
strand-aware mapping、nearest-TSS tie、一対多edge、固定GENCODE参照も検証します。

## ATAC遺伝子セット検定（探索的）

各群2サンプルのように、個々のpeakがpadjで有意にならない設計向けです。ATACタブでpeakを遺伝子に対応付けた後に、
「遺伝子セットのaccessibility検定（探索的）」が現れます。遺伝子セット（同梱のKEGG、貼り付けた遺伝子リスト、GMTファイル）
ごとに、近傍peakのlog2倍率変化の平均が、ランダムに選んだ同数の遺伝子セットから外れているかを、並べ替えで検定します。
「差が無い」ことを示すものではなく、関連を見るだけの探索的な結果で、peak単位のpadjやRNAのpadjとは結合しません。p値は、遺伝子をどれも同じ程度にばらつく独立な単位とみなして
計算しているため、peakの数が違う遺伝子や近接する遺伝子の集合では、小さすぎることも大きすぎることもあります。padjはその実行で検定した集合の
全体だけが対象で、並べ替えの回数が少ないと、p値の下限のために有意な集合が出ないことがあります（画面に数を示します）。

- 背景遺伝子は、検定済みpeakが1つ以上対応付いた遺伝子です。定義と数は画面とExportに出ます。
- 「強度依存の偏りを取り除く」は、2群のリード深度の違いが倍率変化をpeakの強さに応じて傾けるのを、強度の近いpeakの
  中央値を引いて補正します。強度の列（baseMean）を持つDAR表でのみ使えます（count matrixからBRIMで計算したものは持っています）。ゲノム全体でpeakの強さに沿って動く本当の変化も、この補正で一緒に消えます。
- 検定できない集合（背景に3遺伝子未満など）は「検定していない」と表示し、「有意でない」とは扱いません。
- 乱数の種と回数を指定でき、同じ設定なら同じ結果になります。peakの対応付けやATAC結果が変わると、結果は破棄されます。
- Exportに `ATAC/gene_set_tests.csv`、`ATAC/gene_set_test_genes.csv`、`ATAC/gene_set_test_summary.json` が加わり、
  manifestの `settings.atac.gene_set_test` に設定が記録されます。

制約と未解決の問いは `docs/atac_gene_set_test_design_20261210.md` にあります。

ATAC結果には「peak単位の検定の点検（p値の分布）」も表示されます。変化の無いpeakのp値が一様なら、0.5未満の割合は半分程度
かそれ以上になります。これが大きく下回る（p値が1の側に偏る）と、検定が保守的で本当の変化を見逃している可能性があるため、
「有意なpeakが無い」を「変化が無い」と読まないよう警告します。原因（繰り返しが少ないときの分散の過大推定、低カウントなど）は
区別できません。p値は変更しません。
統合サブタブの証拠表では、遺伝子リストで絞り込めます（指定した遺伝子のpeakはすべて表示）。

ATAC結果の「bigWigファイルのシグナル表示」では、遺伝子（対応付けたpeakの範囲）または領域を指定して、サンプルごとのカバレッジをDARのpeakと並べて見られます。大きなファイルはパスを貼り付けてください。パスで指定したファイルはその場で読み、描画のために読むのは指定した窓だけです（記録のSHA-256を計算するため、各ファイルを1回だけ全体も読みます）。追加のソフトウェアは不要です。アップロードしたファイルは、まずBRIMを動かしているコンピュータへ全体が送られます。表示は記述的で、検定は行いません。

## ATAC core（Phase 1、Python API）

`brim_atac.py`はStreamlitをimportせず、DataFrameと明示設定だけを受け取ります。
count matrixは`chr1:100200-100700`形式または`chrom,start,end`列形式、解析済みDARは
標準列または対応aliasを受け付けます。座標系、genome build、正規化方式、padj/LFC閾値は
推測せず呼び出し側が指定します。サンプル入力は`sample_data/BRIM_ATAC_*`にあります。

count matrixの正規化はDESeq2 median-of-ratios、total reads in peaks、user-supplied
size factorsに対応します。事前フィルタは既定無効で、有効時の初期候補は、比較する2群（基準群・比較群）の
サンプルの合計count 10未満のpeakを除外する設定です。選択方式、size factor、入力・除外・解析peak数は返却DataFrameの
`attrs`に保持され、共有manifestへ記録されます。

## 有意性の判定規則

実装は `brim_significance.py` の1か所です。RNA側の集計・図・遺伝子リスト・メタ解析はすべてここを呼びます（アプリ内に比較式を直接書くとテストが失敗します）。
BRIM全体（RNAの表示・集合解析、ATAC、統合、TF、motif）で同じ規則を使います: **padj < 閾値** かつ **|log2FC| >= 閾値**（log2FC = 0 は方向を持たない）。padjがちょうど閾値の遺伝子・peakは有意としません。NAは検定されていない（not_tested）として別扱いです。

## RNA結果とprovenance

**低カウント遺伝子の注意:** PyDESeq2 0.5.4はWald検定で期待カウントの下限処理（R版DESeq2は`minmu`=0.5）を行わないため、極端にカウントの少ない遺伝子では標準誤差とp値がR版よりやや大きく出ることが合成データで確認されています（有意判定への影響は小さい例でした）。また、PyDESeq2のばらつき（dispersion）の傾向線の当てはめはR版DESeq2と手順が異なり（下限に張り付いた遺伝子も当てはめに含めます）、1つの実データではばらつきが数%低く出て、極端に低カウントの遺伝子のlog2FCがわずかに異なりました（有意判定への影響は未確認）。BRIMはライブラリを変更しません。画面にも同じ注意を表示します。

DEG結果には`padj_is_na` / `lfc_is_na`が含まれます。これらはPyDESeq2の元の
欠損値を表し、従来の数値補完（padj=1、log2FoldChange=0）は維持されます。
`padj_is_na=True`を「検定済みで有意でない」と解釈しないでください。

ExportのZIPには既存のCSV等に加えて`Provenance/manifest.json`と
`Provenance/manifest.md`が含まれます。ATAC-only解析でも、標準DAR、有意DAR、条件に応じた
count matrix・peak--gene edge・unmapped peak・validation・固定reference metadataを同じ
shared manifest経路で出力します。単独ダウンロードも同じ内容です。
旧`reproducibility_report.json`からの項目対応はCHANGELOGに記載しています。

manifestは環境・入力・設定・件数・外部サービスを記録します。アップロード原本の
SHA-256は`inputs.rna.source_files`、アプリが保持してZIPに出力するcount matrixの
SHA-256は`inputs.rna.count_matrix`に記録します。後者はID変換・重複処理後の行列で、
UTF-8 CSVの実際の出力バイト列を対象とします（OSの改行差でもハッシュは変わります）。
サンプルデータや既にメモリ上にある結果で原本がない場合、原本情報を捏造せず空欄にします。
NAフラグのない旧結果のNA件数は`null`です。

## ネットワーク通信

通常のローカル解析では、同梱のgene-setおよびTF networkを使用します。既存機能のうち、
ユーザー操作でオンラインID mappingを選択した場合はmygene.infoへ遺伝子IDを、
STRING networkの取得を実行した場合はstring-db.orgへ遺伝子リストを送信します。
該当操作の前に送信先・内容種別を表示し、ユーザーによる照会をmanifestへ記録します。
実行したHTTP試行は、その後の入力検証の成否によらず記録します。
manifestの`services`は次のように区別します。

- `external_services_used`: 現在の入力に属し、成功または部分成功した照会のサービス名。
- `events`: 現在の入力に属する照会。失敗した照会も結果を明示して保持します。
- `external_service_events`: セッション全体の照会履歴。入力差し替えでは消去しません。
  `event_id`で現在の`events`と対応し、`source`に入力名・SHA-256（複数StudyではStudy名も）、
  `input_outcome`に`accepted` / `rejected` / `not_applicable`を記録します。
  全Studyの採用前に失敗した場合、その読み込みの照会はすべて`rejected`です。

各照会の`lookup_outcome`は`success` / `partial` / `unmapped` / `failed`、
`access`は`network` / `cache`です。`requests`には実際のHTTP試行ごとに日時・
HTTP status・結果・例外の型を記録します。送信IDや応答本文、例外メッセージは保存しません。
キャッシュ再利用の照会も履歴に残りますが、その照会の`requests`は空で、
過去のHTTPを新規通信として数えません。通信途中は`pending`として記録されます。
履歴はStreamlitセッション内の記録であり、アプリ終了を越える永続ログではありません。
manifestのダウンロードは、DEG結果・一括DEG結果・ATAC解析結果のいずれかがあるときに利用できます。

### ユーザーデータを送らない通信と既定設定

上記の照会とは別に、次の通信が発生します。いずれもユーザーのデータは含みませんが、IPアドレスなどは相手に見えます。

- 画面表示のたびに、ブラウザが Google Fonts（fonts.googleapis.com / fonts.gstatic.com）へフォントを取得しに行きます。
- 図をPNGにするたびに、plotlyの画像出力（kaleido）が数式表示用の MathJax を cdnjs.cloudflare.com から取得します。
- Streamlitの匿名の利用統計は、同梱の`.streamlit/config.toml`で無効にしています。

完全にオフラインで使う場合は、これらを遮断しても解析結果は変わりません（フォントは代替書体になり、図の数式表示だけが影響を受けます）。
`streamlit run`は既定で全ネットワークインターフェースで待ち受けます。認証機能はないため、共有ネットワークでは
`streamlit run Bulk_RNAseq_Analyzer.py --server.address 127.0.0.1`のように自分のPCだけに限定してください。

### CSVを表計算ソフトで開くときの注意

書き出すCSVには、アップロードされた遺伝子名・サンプル名・群名・peak IDなどをそのまま含めます。`=`、`+`、`-`、`@`で始まる名前は、
ExcelやGoogleスプレッドシートで開くと数式として評価されることがあります。信頼できない入力ファイル由来の結果は、
表計算ソフトで直接開かず、テキストエディタやPython/Rで読むか、列を「テキスト」としてインポートしてください。
BRIM自身が再読み込みするため、CSVの値は変更しません。

## ライセンスと同梱データ

BRIMのコードおよび本リポジトリで新規作成した文書は[MIT License](LICENSE)です。
第三者由来の同梱データには、それぞれの出典・利用条件が適用され、MIT Licenseの対象外です。

特に`references/drg_mouse.csv`および`references/spinal_cord_mouse.csv`は、
Petitprez et al., *Genome Medicine* 12, 86 (2020),
[doi:10.1186/s13073-020-00783-w](https://doi.org/10.1186/s13073-020-00783-w)
に由来するGPL-3.0データです。これらのファイルを再配布または改変する際はGPL-3.0と
原著の条件に従ってください。コードと当該データは別個に管理されます。

同梱のKEGG/GO gene setとCollecTRI/DoRothEA networkについては、各ディレクトリの
READMEを参照してください。

`references/genome_annotations/`には、GENCODE Human Release 48（GRCh38.p14）と
Mouse Release M25（GRCm38.p6）から生成したgene/TSS gzip TSVを同梱します。
GENCODEデータは[open access](https://www.gencodegenes.org/pages/data_access.html)です。
release、公式download URL、元GTFと生成物のSHA-256、生成スクリプトは同ディレクトリの
`manifest.json`に固定しています。release更新は結果の再現性に影響するため、参照データと
manifestを別コミットで意図的に更新し、CHANGELOGへ記録します。

## 開発への参加

開発・テスト・変更方針は[CONTRIBUTING.md](CONTRIBUTING.md)を参照してください。
設計上の境界は[ARCHITECTURE.md](ARCHITECTURE.md)、実装順序は[PLAN.md](PLAN.md)、
科学的・技術的な不変条件は[AGENTS.md](AGENTS.md)に定義されています。

## 検証（シミュレーションの真値との照合）

真の答えが分かる合成データ（負の二項分布、既知のDEG/DAR、RNAとATACの遺伝子レベルの設計）で、BRIMの解析が仕込んだ信号を回収し、偽陽性を抑えているかを測っています。結果は [docs/validation_report.md](docs/validation_report.md)（再生成: `python validation/generate_validation_report.py`）、自動テストは `tests/test_validation_synthetic.py` です。これは負の二項分布を仮定した合成データでの確認であり、実データでの正確さや他ソフト（R DESeq2）との一致を示すものではありません（R がある環境では `validation/synthetic_deseq2_comparison.py` で比較できます）。
