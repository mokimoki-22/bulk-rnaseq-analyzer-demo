# Phase 7: 検証と公開準備の計画

- 状態: Phase 7のGSE157359事前確認中。実データ検証・公開は未完了。現在の作業はPLAN.mdのCurrent development statusを優先し、以下の過去のP7.6/P7.7記載は当時の履歴として読む。
- 判断: 監査役C（2026-11-28）。Phase 6はA・B GO、CI・手動確認後に完了。
- 制約: AGENTS.mdのI-1〜I-6を維持し、アプリに新たな通信、外部実行、依存を追加しない。検証ゲートと公開ゲートを分離する。

## 1. 作業順と停止条件

1. **検証プロトコルの固定:** 一般原則としてデータ取得・結果を見る前に候補、選定基準、primary contrast、設定、評価指標と権利確認手順を記録し、A・B監査を受ける。GSE157359は原著と一部データを既に閲覧しているため、今後の固定を盲検や結果非依存の事前登録と呼ばない。閲覧範囲とバイアスを記録し、C/A/Bが判断する。データセットの正式採用は未確定。
2. **公開データの適格性・権利確認:** 原著・アクセッション・バージョン・取得日・URL・利用条件と再配布可否を確認。データの取得、ソースや派生fixtureの再配布は別途ユーザーの許可を得る。許可前はリポジトリやreleaseに入れない。
3. **固定入力とケーススタディ:** 条件を満たすデータが確保できた後、設定と手順を固定して2回実行し、表・分類件数・対応付け・provenanceを再現する（時刻・環境情報を除く）。外れた場合は原因を記録して停止する。protocol、比較契約、HOMER公開分岐、fixture生成規則はA・B GO後にのみ実装する。
4. **比較・外部結果の検証:** §3の比較、ユーザーが提供または明示的にローカル利用を認めた場合のみ§4の実HOMERヘッダー確認。未知ヘッダーは黙って許容せず、C/A/Bへ変更案を戻す。
5. **配布・操作確認:** §5のWindows環境、既存外部API、独立したwet-lab利用者による操作とREADME再現性を確認する。実通信は明示操作後のみ。参加者の同意と都合を確認し、個人情報や研究データをcommitしない。
6. **検証ゲート:** 手順・結果・制約、関連テストとUbuntu/Windows × Python 3.11/3.12のCIを記録し、A・B実装後監査を受ける。
7. **公開ゲート:** release checklist、導入手順、tutorial、CITATION.cff等の準備は計画可能。GitHub release・tag、DOI登録、データや資産の公開は検証後にユーザーの明示許可を得る。

## 2. 対象データと固定項目

候補（設計書§17.3）: GSE74912、ENCODE、TCGA ATAC atlas。候補の適格性・権利は未確認であり、採用を意味しない。

適格基準: 同一biosampleに対応するRNA/ATACと明示的な対応表、独立した生物学的サンプル（各群3以上を推奨。v1は3以上、v2は明示policyと警告付きで1・2も許容し、1対1解析は停止）、species/build/群/対応関係の原資料、対応build（hg38またはmm10）の座標、BRIMで再現可能なcount等の入力、利用・再配布条件の確認。buildの推測や暗黙のliftoverは禁止。満たさなければ他候補を検討する。

実施前に固定する項目: 原著・accession・取得元URL・版・取得日・ライセンス/利用条件・再配布判断、RNA/ATACの1対1対応表、species/build・遺伝子ID・座標系、1つの主比較（reference/test）、前処理・正規化・閾値・mapping設定、入力と参照のchecksum、解析単位、結果保存先。候補採用・権利確認後、結果生成前に`validation/phase7_case_protocol.json`と`scripts/generate_phase7_fixture.py`を固定・レビューする。原著に記載されたRNA方向のgeneを1件以上、ATAC/peak-geneを1件以上選び、canonical ID、測定種別、方向、原著の図表位置を事前記録する（TFは原著で直接報告される場合のみ）。結果はmatch/mismatch/not_observed/not_tested/not_mappableを区別する。fixture生成は事前指定したsample/rowの明示リストとcanonical sortを使い、結果を見て選別せずinput/output SHA-256を記録する。再配布不可なら許諾済みの取得手順・hash・metadata・生成手順のみを保存する。

**P7.2完了・P7.3（C判断、2026-11-28）:** P7.2はcommit `cdaf2a0`、関連106件、CI run `46217008356`の4環境成功、A・B最終GOをもって完了。P7.3は未記入case protocol template、ネットワーク・Streamlit非依存のvalidator、架空データのみのテストに限定し、実装前A・B監査と実装後A・B監査・C判断を必要とする。case ID、原著/accession/version/source/license・再配布と利用許可の状態、species/build/reference release・checksum、primary contrast、RNA/ATACの明示1:1対応、閾値・mapping、source logical IDとSHA-256、実行前の選択規則と固定sample/rowリスト、RNA及びATAC/peak-gene anchor各1件以上を要求する。anchorはcanonical ID・原著の方向・測定種別・図表位置を記録し、TFは原著の直接報告がある場合のみ許容する。未記入、重複、contrast不整合、根拠不足を拒否し、決定的な検証済み形式を返す。個人環境のpath、credential、host、raw dataを保存せず、実データの真偽を推測・取得しない。候補選定、actual protocol、fixture generator、実HOMER、UI・core・通常export、通信、公開は含めない。実データ取得・実HOMER・公開や再配布は別途ユーザーの明示許可が必要。

### P7.3事前契約（C判断、実装前A・B再監査GO）

事前protocolと実行後manifestを分離する。未記入templateは有効caseではない。P7.3は`validation/phase7_protocol.py`の純粋validator、`docs/phase7_case_protocol_template.json`、`tests/test_phase7_protocol.py`のみ。I/O、通信、CLI、実case、fixture生成、既存機能変更は含めない。validatorは入力を変更せず決定的な正規化結果を返し、全階層で未知key、未記入値、version 1以外を拒否する。

- top-level exact keys: `schema_version`, `case_id`, `study`, `rights`, `inputs`, `genome`, `gene_id_contract`, `coordinate_contract`, `analysis`, `sample_pairs`, `fixture_selection`, `anchors`, `expected_outputs`。IDはASCII英字開始・英数字/`_.-`の最大64文字、SHA-256は小文字16進64桁。listは定義keyで昇順・重複なし。
- `study`: `paper_identifiers`（`doi`, `pmid`の少なくとも一方）、`accession`, `dataset_version`, `source_url`。`rights`: `source_use_status=verified`, `redistribution_status=authorized|not_authorized`, `metadata_human_review=confirmed`, `license_human_review=confirmed`, `user_local_processing_authorization=authorized`, `license_label`, `license_url`。URLはHTTPS、credential/port/query/fragmentなし。人手確認の記録の形式を検査するだけで、権利や原著の真偽は検証しない。データ取得は別途ユーザー許可が必要。
- `inputs`: `logical_id`, `role`, `format`, `sha256`。roleは`rna_counts`, `rna_metadata`, `atac_counts`, `atac_metadata`, `reference_annotation`が各1件、formatはcsv/tsv。`genome`: `species`, `build`, `reference_release`, `reference_sha256`はreference inputと整合。`gene_id_contract`: `rna_gene_id_type=gene_id`, `reference_gene_id_type=gene_id`, `matching_rule=exact`, `transform=none`。`coordinate_contract`: 入出力座標系、染色体表記、座標変換とchr表記変換をそれぞれ明示。矛盾・liftoverは拒否。
- `analysis`: `primary_contrast`, `rna_contrast`, `atac_contrast`（各`reference`, `test`、3者一致）、`rna_lfc_inverted`, `atac_lfc_inverted`, `transform_log`, `thresholds`, `mapping`。LFC logはP7.2契約と同じRNA/ATAC各1要素の配列、閾値はcoreの4項目、mappingは`promoter_upstream=2000`, `promoter_downstream=500`, `nearest_max_distance=100000`。暗黙の反転は行わない。
- `sample_pairs`: `pair_id`, `rna_input_id`, `rna_sample_id`, `atac_input_id`, `atac_sample_id`, `group`。入力roleを参照、各IDは一意、primary contrastの各群に3組以上。`fixture_selection`: `selection_rule=explicit_predeclared_ids`, `selection_uses_results=false`, `sample_pair_ids`, `rna_gene_ids`, `atac_peak_ids`。空・重複・存在しないsampleは拒否し、両群各3組以上、結果に基づく選別を許さない。
- `anchors`: `anchor_id`, `kind`, `gene_id`, `peak_id`, `expected_direction`, `evidence_location`, `directly_reported`。RNA gene及びATAC peak-geneを各1件以上、TFは直接報告時のみ。canonical ID、原著方向、図表位置を必須とし、選択IDとの整合を検査する。統合classや実行結果を事前期待値にしない。
- `expected_outputs`: `logical_id`, `artifact_kind`, `contract_version`のみ。事前に未知の出力hashは含めない。将来の実行後manifestはsidecarとしてprotocol hashと各output ID/hashを記録し、自身は列挙しない（P7.3では生成しない）。
- syntheticのみで正常・決定性・入力不変性、未知key、型/ID/hash/URL、権利未確認、対照逆転、pair/群/選択/anchor/座標不整合と結果依存選択を検査する。P7.1/P7.2とmultiomics関連も再確認し、A/B実装後監査と4環境CIを受ける。

**公開API・template回帰・境界（C判断）:** `validate_phase7_protocol(protocol: Mapping[str, object]) -> ValidatedPhase7Protocol`は入力非破壊で、成功時frozen dataclass（`canonical_json`, `sha256`, `as_dict()`のdeep copy）を返す。canonical JSONはUTF-8、object key sort、固定separator、配列は契約上のcanonical順。失敗時は`Phase7ProtocolValidationError(ValueError)`に、frozen `ProtocolIssue(code, path, message)`のtuple `issues`を集約する。pathはRFC 6901 JSON Pointer（rootは空文字）、`(path, code)`昇順、messageに秘密や絶対pathを含めない。コードは`invalid_root_type`, `missing_key`, `unknown_key`, `invalid_type`, `invalid_value`, `invalid_identifier`, `invalid_sha256`, `invalid_https_url`, `placeholder_value`, `duplicate_value`, `not_canonical_order`, `rights_unverified`, `invalid_reference_contract`, `invalid_coordinate_contract`, `contrast_mismatch`, `invalid_transform`, `invalid_thresholds`, `invalid_mapping_contract`, `invalid_pairing`, `insufficient_group_replicates`, `invalid_selection`, `invalid_anchor`, `invalid_expected_output`, `forbidden_output_hash`に限定する。root非Mappingや未知versionを含め専用例外で返す。実template JSONをテストで読み、`__REQUIRED_*__` placeholderにより必ず`placeholder_value`で拒否されることを検証する。`ARCHITECTURE.md`にvalidation-only、標準ライブラリのみ、Streamlit/network/filesystem/CLI/production importなし、権利や論文の真偽判定なしの境界を追記する。templateはdocsであり実行資産ではない。

**C追補・P7.3 v1詳細:** 座標契約のexact keysは`input_coordinate_system`, `analysis_coordinate_system`, `input_chromosome_style`, `analysis_chromosome_style`, `coordinate_transform`, `chromosome_transform`。analysisは`zero_based_half_open`、coordinate transformは`none`または`one_based_closed_to_zero_based_half_open`、chromosome transformは`none`/`add_chr_prefix`/`remove_chr_prefix`。入出力と整合する2操作の同時指定を許し、liftoverは禁止。case/logical/pair/anchor IDはASCII `^[A-Za-z][A-Za-z0-9_.-]{0,63}$`、gene/peak/sample IDは`^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$`、exact case-sensitive照合。group/species/build/release/license labelはNFC済み1–128字、Unicode英数開始、Unicode英数/space/`_-.`のみ、前後space不可。TF方向は`expression_up`, `expression_down`, `motif_enriched`, `motif_depleted`、RNAは`up/down`、ATACは`opening/closing`。DOIは小文字`^10\.[0-9]{4,9}/[-._;()/:a-z0-9]+$`、PMIDは`^[1-9][0-9]{0,8}$`。URLは小文字scheme/ASCII hostのHTTPS、credential/port/query/fragmentなし、安全なpath segmentのみ。URL本文、認証token、reviewer名、自由note、ローカルpathを保存しない。

配列はinputsをrole順（rna_counts、rna_metadata、atac_counts、atac_metadata、reference_annotation）、sample_pairsをpair_id順、fixture各ID listを辞書順、anchorsをanchor_id順とする。expected_outputsは次のartifact_kindを各1件、記載順としlogical IDは一意: `nearest_peak_candidates_csv`, `nearest_only_edges_csv`, `full_brim_gene_summary_csv`, `nearest_only_gene_summary_csv`, `peak_mapping_comparison_csv`, `gene_comparison_csv`, `all_class_crosstab_csv`, `tested_class_crosstab_csv`, `not_tested_involved_crosstab_csv`, `not_in_rna_results_involved_crosstab_csv`, `class_jaccard_csv`, `comparison_summary_json`, `fixture_manifest_json`, `anchor_evidence_csv`。最初の12件のcontract_versionは`phase7_nearest_comparison_v1`、最後の2件はそれぞれ`phase7_fixture_manifest_v1`、`phase7_anchor_evidence_v1`。execution manifestは自己hashを除く別sidecar。順序補正や暗黙変換をせず不正として拒否する。

**P7.3完了・P7.4（C判断）:** P7.3はcommit `8850d07`、関連157件、CI run `46222558379`の4環境成功、A・B最終GOをもって完了。P7.4は`validation/phase7_execution_manifest.py`とsynthetic testsに限定し、validated protocolとexecution manifest Mappingの純粋な照合・canonical化のみを行う。manifest exact keysは`schema_version`, `protocol_sha256`, `outputs`、各outputは`logical_id`, `sha256`のみ。protocol hashの一致、P7.3の14 output IDの完全一致・重複なし・canonical順、小文字SHA-256を要求し、時刻・host・path・manifest自身のhashは許さない。入力を変更せず決定的なJSON/hashと機械可読の安定した検証errorを返す。正常・不足・重複・順序・不正hash・余分なfield・protocol hash不一致・入力不変性を合成入力で検証し、ARCHITECTUREにvalidation-only境界を追記する。実ファイルのhash計算、filesystem走査、CLI、fixture生成、通信、production変更は含めない。実装前A・B設計監査、実装後A・B監査・C判断を必要とする。

**P7.4詳細契約（C判断、A・B再監査GO）:** `validate_phase7_execution_manifest(manifest: Mapping[str, object], protocol: Mapping[str, object] | ValidatedPhase7Protocol) -> ValidatedPhase7ExecutionManifest`。protocolのpublic dataclass属性を信頼せず、毎回データをP7.3 `validate_phase7_protocol()`で再検証し、再計算したJSON/hashを使用する。protocol不適格はP7.3 `Phase7ProtocolValidationError`、manifest不適格は専用`Phase7ExecutionManifestValidationError(ValueError)`に`ProtocolIssue` tupleを格納し、RFC 6901 JSON Pointerと`(path, code)`昇順とする。成功値はfrozen dataclassの`canonical_json`, `sha256`, `protocol_sha256`, `as_dict()`のdeep copy。manifest versionは文字列`phase7_execution_manifest_v1`のみ、rootは`schema_version`, `protocol_sha256`, `outputs`、outputsはlistで各要素`logical_id`, `sha256`のみ。protocol hashは再計算値と一致、output IDは検証済みprotocolの14件と同順、hashは小文字16進64桁。未指定/未知key、重複、不足、余分、順序違反を拒否し、入力を補正しない。JSONはUTF-8、ensure_ascii=False、key sort、固定separator。timestamp/path/host/自己hash等を許さない。raw JSON reader・重複key検出・実ファイルの存在やhash照合は対象外で、宣言値の形式と対応だけを検査する。

manifest error codeは`invalid_protocol_representation`, `invalid_root_type`, `missing_key`, `unknown_key`, `invalid_type`, `invalid_value`, `invalid_sha256`, `protocol_sha256_mismatch`, `invalid_output_id`, `duplicate_value`, `missing_expected_output`, `unexpected_output`, `not_canonical_order`。エラーメッセージに秘密・絶対pathを含めない。合成入力で正常・決定性・入力不変、Mapping/UserDict、偽造protocol、不正型、version、未知/欠落key、protocol hash不一致、14出力の不足・余分・重複・順序違反・hash不正を試験。P7.1–P7.3回帰を維持。ARCHITECTUREにP7.3 validatorとstdlibのみに依存するvalidation-only、filesystem/network/CLI/Streamlit/production/通常ZIP非接続を記録する。

**P7.4偽造containerへの補足（C判断）:** exact `ValidatedPhase7Protocol`は`canonical_json`を重複key拒否で安全に復元してからP7.3で必ず再検証し、`.sha256`は使用しない。非canonicalなJSONでもunique keyを持ちP7.3意味検証に合格すれば、再生成されたJSON/hashを使う。containerが非文字列・不正JSON・重複key等で復元不能ならP7.4 errorの`invalid_protocol_representation`、path `/protocol`で拒否し、subclassも許可しない。復元可能だがP7.3の意味契約に違反するprotocolはP7.3 errorとする。上記は既存containerの内部表現復元に限定し、manifestのraw JSON readerは作成しない。偽造hash・非canonical有効JSON・不正JSON・重複key・不正protocolを回帰試験する。

**P7.4完了・P7.5（C判断）:** P7.4はcommit `31596e3`、関連197件、CI run `46282245107`の4環境成功、A・B最終GOをもって完了。宣言hash/IDの整合性のみを検査し実ファイルの存在・内容一致は証明しない。P7.5は§2の既存候補について公開原著・公式カタログ・利用条件を読み、同一biosampleのRNA/ATAC対応、各群3以上、contrast、build、count、論文のRNA/ATAC根拠、アクセス・権利と再配布条件を出典付きで比較し、未確認・不適格・制約と実行前検証計画を記録する公開資料調査のみ。調査日時・資料版・事実と未確認を明記し、A・Bが独立監査しCが候補を推奨する。候補の本採用、研究用データや補助ファイルの取得・ローカル処理、実解析・fixture作成、実HOMER、外部API実通信、第三者参加、公開・再配布は含まない。採用・取得・処理は対象・容量・保存先・条件・再配布有無を具体化し、ユーザーの明示許可を得る。公開研究データ原本・派生物は許可なくcommitしない。

**P7.5完了・P7.6（C判断）:** `docs/phase7_public_candidate_review.md`に比較・根拠・未確認を記録しA・B最終GO。TCGA ATAC atlasはpairedデータの報告と公開count掲載を根拠に、公開資料上の追加調査を優先するが、候補の本採用や1:1適格性・権利の確定ではない。P7.6は公開Web資料・metadataだけで特定2群、各群3以上の独立biosampleの1:1対応、build・count・原著の方向付きanchor、公開状態、具体的ファイルサイズ/利用条件を調査し、不明は不明と記録する。研究用データ/補助ファイルの取得、APIによる実データ取得、actual protocol固定、解析、候補本採用は含めない。A・B監査とC判断を受け、採用・取得・ローカル処理には対象・容量・保存先・処理・利用条件・再配布有無を具体化してユーザー明示許可を得る。

**P7.6完了・P7.7案（C判断）:** 公開資料調査は`docs/phase7_tcga_public_metadata_review.md`に記録し、A・B文書再監査GO。Cは食道がんEAC/ESCCを追加調査の暫定優先と判断するが本採用ではなく、厳密な試料対応・方向付きanchor・データ/権利の可否は未確定。当時の次の案は原著Data S1補助資料1件の取得・ローカル構造確認であり、取得元・サイズ・利用条件・保存先・目的・禁止範囲を上記文書に記録した。P7.6の対象外であるため、当時はユーザーの明示許可があるまで着手しない方針だった。その後、許可を得て補助資料をローカル確認した。実count・解析・fixture・公開/再配布・repositoryへのcommitは含まなかった。

## 3. nearest-gene比較

本体UI/通常ZIPとは別に`validation/nearest_gene_comparator.py`のStreamlit非依存純粋関数、将来の`scripts/run_phase7_nearest_comparison.py`ローカルCLI、`tests/test_phase7_nearest_comparator.py`を用いる。必須`--output-dir`配下へ成果物を保存し、データ/派生表のcommit・releaseは再配布許可後のみ。入力は標準RNA/DAR、同一reference annotation（species/build/release/checksum）、contrast/threshold、TSS候補、full-BRIM edge。fullはpromoter（上流2000・下流500 bp）+ nearest TSS（最大100000 bp）とし、user-provided mapping混入時は停止する。nearest-onlyは同じDAR/TSS/build/距離を使いpromoterを含まない。最短距離tie候補を全保存しcanonical gene_id辞書順で1候補選択、候補なし/距離外は`unmapped_max_distance`。元の一対多edgeは不変。

**P7.1（最初の内部作業）:** 上記の比較用純粋関数と決定的synthetic testsのみ。DataFrameと明示settingsを入力とし、file I/O・CLI・実case protocol/fixture generator・HOMER公開UI変更は含めない。schema/version、列・return・順序をdocstringに記録し、tie/unmapped、一対多不変、3種の未検定とtested/unmapped、mixed、core class、入力不正と入力順独立を検証する。新規テストと既存`test_atac.py`・`test_multiomics.py`を実行し、A・B実装後監査を得る。次の作業はCが別途判断する。

**P7.2（C判断）:** `scripts/run_phase7_nearest_comparison.py`を追加し、RNA/DAR/reference/full-edge CSVとsettings JSON、必須`--output-dir`を明示的に受けて比較結果をcanonicalなローカル成果物に書く。RNAの`gene_id_type`をsettingsで明示、full edgeのlist列は`mapping_methods_json`/`mapping_evidence_types_json`のJSON配列のみ受理し推測やPython reprは拒否。出力先は存在しない新規directoryだけ。時刻・ホスト名・絶対pathを出さず、入力・出力hash、固定settings、build/release、集計・警告を記録する。2つの新規出力先で合成入力の科学成果物とsummaryがbyte/hash一致すること、不正JSON・ID・欠損入力・既存outputを拒否することを確認。P7.1・P7.2・ATAC・multiomicsテストとA/B実装後監査を必須とする。実データ、HOMER、ネットワーク、公開は含まない。

**P7.2出力安全性（C判断）:** 同一親のstagingで全成果物を作成・hash確認後、final directoryを排他的`mkdir`で予約し、ランダムtoken入り`_BRIM_COMPARISON_INCOMPLETE.json`を排他的作成する。stagingの完全ファイルは`os.link`等の既存destinationを置換しない方法で公開。最後に同じtoken、summaryのSHA-256、artifact hashesを含む`_BRIM_COMPARISON_COMPLETE.json`を排他的作成する。INCOMPLETEは保持し、COMPLETEの存在・token一致・hash検証が有効条件。途中失敗時に予約済みfinal directoryを自動削除せず、再利用・上書きを拒否して手動調査を求める。stagingのみ安全にcleanupする。既存output拒否・中断・destination競合の試験を追加し、token入りsentinelは2回のbyte一致比較から除く。

P7.2ではproductionの`brim_atac.py`/`brim_multiomics.py`の計算・UI・通常exportを変更しない。比較専用P7.1モジュールのみを限定拡張し、各方式で既存integration/classify/summaryを1回ずつ呼んだ結果を返す。成果物`comparison_summary.json`のhash一覧は自己参照を避け同JSON自身を除く全成果物を対象とし、scopeと対象名を記録。summary自身は外部テストで2回のSHA-256一致を確認する（C判断）。

P7.2 settingsは`schema_version`、`gene_id_type`、`genome_build`、`reference_release`、`max_distance`、`promoter_upstream`、`promoter_downstream`、`thresholds`、`rna_contrast`、`atac_contrast`、`rna_lfc_inverted`、`atac_lfc_inverted`、`transform_log`のexact keysのみ。contrastは`reference`・`test`を明示し各群が異なり両方式の順序が完全一致することを要求。各ラベルはUnicode文字/数字/space/`_-.`だけの1〜128文字とし、path、URI、control文字、`..`は拒否。日付的な群名自体は許す。反転flagはJSON boolean必須。`transform_log`はrna/atacの各1要素typed配列で、反転falseは`operation: none`のみ、trueは`negate_log2_fold_change`、`reason_code: source_contrast_reversed`、逆順のsource/result contrastのみ。自由記述や未知キーは禁止。CLIはLFCを自動反転せず宣言をsummaryへ保存する（C判断）。

**P7.1入力契約の明確化（C判断）:** RNAは`attrs['gene_id_type']=='gene_id'`の標準化済みデータのみ、`gene_key`は非欠損・空白なし・unique。comparatorはversion suffix除去やalias/ID変換を行わない。TSS referenceのgene_idも非欠損・空白なし・uniqueとし、複数TSS行やedgeのreference ID不一致は拒否する。gene_symbolは表示用であり比較キーにしない。symbol入力や複数TSSの対応は別途変換契約・A/B/C判断を要する。

full edgeは`merge_peak_gene_evidence()`のlist列を保持した直接出力とする。`promoter`ならmethodsはpromoterのみ・evidenceはpromoter_overlapのみ、`nearest_tss`ならnearest_tssのみ・distance_based_candidateのみ。`multiple`はmethodsが重複なしでちょうどpromoterとnearest_tss、evidenceがちょうどpromoter_overlapとdistance_based_candidateの場合のみ受理。表示用の順序はpromoter、nearest_tssに正規化するが元edgeは変更しない。user_provided、未知・不整合、文字列化list、重複peak/gene pair・edge_id、build/release不一致はactionable errorで停止。symbol入力・空/重複ID・reference不一致・正当なmultipleと不正な各形式の受理/拒否をsynthetic testで確認する。

**RNA結果にないmapped gene（C判断）:** coreのinner join前に両方式のmapping gene和集合を作り、方式でmappedかつRNAにないgeneは`not_in_rna_results`、方式でunmappedなら対応する`unmapped_under_*`とする。RNAに行がありNAの場合のnot-testedとは区別し、p値・LFC・flagを捏造しない。`gene_comparison`はcanonical integration classと`full_brim_comparison_status`/`nearest_only_comparison_status`を分離。`not_in_rna_results`を全状態クロス集計に残し、その関与する専用クロス集計も作る。3種not-tested専用集計には混ぜずJaccard・tested集計・class件数から除外する。full/nearest/unionのmapped数、RNA存在数、RNA欠落数、shared率を報告。shared 0なら件数・率を伴うerrorで停止、1以上で80%未満なら強いwarningで継続。片側・両側mappedのRNA欠落、RNA NAとの区別、全行列・専用表、Jaccard除外、低一致警告・0一致停止をsynthetic testで確認する。

成果物: `nearest_peak_candidates.csv`（peak_id、座標、candidate_gene_id/symbol、distance_to_tss、candidate_rank、n_nearest_tied_candidates、selected_for_comparator、tie_resolved_by）、`nearest_only_edges.csv`（標準edge列、mapping_method=`phase7_nearest_only`、mapping_evidence_type=`validation_comparator`、selection_rule）、full/nearestのgene summary、`peak_mapping_comparison.csv`、`gene_comparison.csv`、all/not-tested-involvedクロス集計CSV、`comparison_summary.json`（schema/algorithm version、固定設定、入力/reference checksum、件数、tie/unmapped数）。比較universeは両方式でmappedとなったcanonical gene_idの和集合。片側にない遺伝子は`unmapped_under_full_brim` / `unmapped_under_nearest_only`で保持し、どちらにもmappingされないRNA-onlyは別途件数を報告する。

class別Jaccardは、両方mappedなら双方tested、一方unmappedならmapped側がtestedのgeneのみを母集団とする。`rna_not_tested`、`atac_not_tested`、`both_not_tested`は非有意や欠落に変換せず別集計し、mixed_accessibilityも維持する。tested classはconcordant_activation/repression、discordant_open_down/closed_up、atac_only、rna_only_on_mapped_peak、mixed_accessibility、not_significant。各classの件数、intersection/union、Jaccardを記録し、union 0はnull。`all_class_crosstab.csv`の両軸は全tested・3種not-tested・両unmapped状態で固定し全geneを集計する。`not_tested_involved_crosstab.csv`は同じ全軸を使い、少なくとも片側がnot-testedのセルのみ保持する（その他は0）。補助の`tested_class_crosstab.csv`は双方testedまたは片側unmapped＋他側testedのみ。片側未検定・他側testedやunmappedを欠落させない。独立した正解なしにaccuracy・優劣・因果性を主張せずp値を結合しない。

決定的synthetic testでtie候補・gene_id選択、距離外、promoterとnearestの区別、元edgeの一対多保持、片側unmapped、未検定・mixedの保持とJaccard除外、既存coreのclass境界、必須列/重複IDの拒否を検証。3種の片側not-testedと他側tested/unmappedの組合せがallおよびnot-tested involved表に残りJaccardには入らないことを検証する。再現性は列順・canonical row sort・数値表現を固定し、時刻・環境を除いた正規化CSV/JSONを2回生成してbyte一致。実caseは同一input/reference checksum、別の空output directoryで2回実行し、正規化成果物とsummaryのSHA-256一致を確認する。差異時は停止する。

**状態集計テストの補足（C判断）:** 全状態の組合せは、分類coreを通さない状態表の堅牢性テストで保持を確認する。実core接続試験では科学的に到達可能な組合せのみを用いる。同じgeneのRNA NAは両方式共通のため、片側RNA未検定・他側testedを解析結果として捏造しない。atac_not_tested×tested、3種not-tested×unmapped、rna_not_tested↔both_not_testedなど到達可能な場合を確認する。

## 4. 実HOMER出力

ユーザーが実`knownResults.txt`を提供またはローカル利用を明示許可した場合、原本はgit/releaseに含めず、tool/版/database、build、opening/closing、閾値・背景・checksumを記録する。header認識、行数、matched/partially matched/unmatched、警告と`tf_level3` provenanceを確認する。これはparser互換性確認であり生物学的妥当性の証明ではない。公開は (H) 実出力で検証した上でHOMER互換を主張、または (G) 実検証不能/失敗なら公開UI・README・tutorialからHOMER互換の主張と専用選択肢を除いたgeneric CSV/TSV限定として検証、のいずれかとする。Gでも内部parserと既存テストは削除・弱化せず、公開面にHOMER選択肢がないことを検証する。未検証のままHOMER互換を主張して公開しない。

## 5. Windows・利用者確認

Windows portableの検証は、クリーンな対応Windowsで文書化されたPython 3.11/3.12導入経路を使用する意味であり、単独exeの存在を主張しない。依存インストール、起動・health、RNA単独、人工paired RNA/ATACの導入からLevel 1とexportまで、未申告の外部通信・外部バイナリが不要なことを記録する。既存mygene.info / STRINGの実通信は明示操作後に送信先・結果・manifestを検証する。

実装者以外のwet-lab研究者1名以上がtutorialに従い、入力、群割当、RNA/DAR、mapping、統合、警告の読み取りとexportを試し、つまずきと改善点を記録する。重大な問題は是正後に再確認。第三者がREADMEのみで再現できることも別途確認する。

## 6. 完了条件と未決事項

- 固定プロトコルと権利記録が結果生成前にcommit済み。選定したpaired caseが固定入力・設定から2回再現できる。
- §3の比較がcore出力を保持し、union gene・未対応・tie・class別件数/Jaccard/クロス集計を報告する。
- 実HOMER確認済み、またはHOMER主張・専用公開UIを除いたgeneric限定の公開面を検証済み。
- Windows導入、独立利用者の操作とREADME再現、既存テスト・4環境CI、A/B最終監査を記録する。
- release checklistを整え、ユーザーの明示許可なく外部公開・DOI登録・再配布を行わない。

ユーザー確認が必要: 対象データの取得・利用と再配布、実HOMER結果の提供またはローカル利用、独立利用者の協力、検証後のrelease/DOI。現在はプロトコル案の監査段階であり、これらの許可を推定しない。
