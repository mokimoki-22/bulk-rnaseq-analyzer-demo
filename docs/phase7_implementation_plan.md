# Phase 7: 検証と公開準備の計画

- 状態: ユーザー指定GSE157359を事前確認中。1・2検体を受け付け3以上を推奨する変更は実装・関連試験済み。正式実データ解析・公開は未完了。GSE167488は過去の候補調査として保持。
- 判断: 監査役C（2026-11-28）。Phase 6はA・B GO、CI・手動確認後に完了。
- 制約: AGENTS.mdのI-1〜I-6を維持し、アプリに新たな通信、外部実行、依存を追加しない。検証ゲートと公開ゲートを分離する。

## 1. 作業順と停止条件

1. **検証プロトコルの固定:** データ取得・結果を見る前に、候補、選定基準、primary contrast、設定、評価指標と権利確認手順を記録し、A・B監査を受ける。現在データセットは未選定。
2. **公開データの適格性・権利確認:** 原著・アクセッション・バージョン・取得日・URL・利用条件と再配布可否を確認。データの取得、ソースや派生fixtureの再配布は別途ユーザーの許可を得る。許可前はリポジトリやreleaseに入れない。
3. **固定入力とケーススタディ:** 条件を満たすデータが確保できた後、設定と手順を固定して2回実行し、表・分類件数・対応付け・provenanceを再現する（時刻・環境情報を除く）。外れた場合は原因を記録して停止する。protocol、比較契約、HOMER公開分岐、fixture生成規則はA・B GO後にのみ実装する。
4. **比較・外部結果の検証:** §3の比較、ユーザーが提供または明示的にローカル利用を認めた場合のみ§4の実HOMERヘッダー確認。未知ヘッダーは黙って許容せず、C/A/Bへ変更案を戻す。
5. **配布・操作確認:** §5のWindows環境、既存外部API、独立したwet-lab利用者による操作とREADME再現性を確認する。実通信は明示操作後のみ。参加者の同意と都合を確認し、個人情報や研究データをcommitしない。
6. **検証ゲート:** 手順・結果・制約、関連テストとUbuntu/Windows × Python 3.11/3.12のCIを記録し、A・B実装後監査を受ける。
7. **公開ゲート:** release checklist、導入手順、tutorial、CITATION.cff等の準備は計画可能。GitHub release・tag、DOI登録、データや資産の公開は検証後にユーザーの明示許可を得る。

## 2. 対象データと固定項目

候補（設計書§17.3）: GSE74912、ENCODE、TCGA ATAC atlas。候補の適格性・権利は未確認であり、採用を意味しない。

適格基準: 同一biosampleに対応するRNA/ATACと明示的な対応表、各比較群の独立した生物学的サンプル（3以上を推奨。1・2はv2の明示policyと警告を必須とし、実際の検定可能性は別途判定）、species/build/群/対応関係の原資料、対応build（hg38またはmm10）の座標、BRIMで再現可能なcount等の入力、利用・再配布条件の確認。buildの推測や暗黙のliftoverは禁止。満たさなければ他候補を検討する。

**履歴: GSE157359 n=2の初回許可（2026-11-30）:** ユーザーはSham 2・DD 4を今回の例外として許可し、3以上が望ましく2では不確実性が大きいことの明示を要求。当時は他caseへの一般化を行わず、v1 validatorは各群3未満を拒否していた。その後のユーザー方針とv2については下記を参照。M25参照版付きgene IDとRNAの完全一致は0件。診断上、参照末尾の版番号を除けば42,168/43,629 RNA IDが一致するが、これは正式な変換許可・適合判定ではない。当時は既存契約・テストを変更せず、処理方針と影響を事前報告してA/B監査する方針だった。試料対応、座標、権利等は未確定で、正式case解析はまだ行わない。

**少数検体対応（low-n-user-policy-2026-12-01）:** ユーザー最新方針: 各群1・2検体を受け付け、3検体以上を推奨。1対1は既存PyDESeq2で分散推定不能のため停止、1対2以上は強い警告付きで試行し成功は保証しない。通常RNA/ATACの選択群数・警告を結果/provenanceに記録し、比較切替時の下流結果を無効化。ATAC coreの既定呼出は従来どおり1検体を拒否、UIは明示opt-in。Phase 7 v1は3以上を維持し、v2は明示policyと少数例警告・v2 manifest検証を追加。A/B実装監査GO。関連テスト189件成功（PyDESeq2小標本などの警告あり）。正式GSE157359解析はID整合・試料・座標・権利等が未確定のため未実施。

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

**P7.6完了・P7.7案（C判断）:** 公開資料調査は`docs/phase7_tcga_public_metadata_review.md`に記録し、A・B文書再監査GO。Cは食道がんEAC/ESCCを追加調査の暫定優先と判断するが本採用ではなく、厳密な試料対応・方向付きanchor・データ/権利の可否は未確定。次は原著Data S1補助資料1件の取得・ローカル構造確認案であり、取得元・サイズ・利用条件・保存先・目的・禁止範囲を上記文書に記録した。P7.6の対象外であるため、ユーザーの明示許可があるまで着手しない。実count・解析・fixture・公開/再配布・repositoryへのcommitは含まない。

**P7.7完了・P7.8案（C判断）:** ユーザーの明示許可によりData S1をローカル取得し、A・Bが構造を独立確認。ドナー単位のRNAデータ有無とATAC側の組織片・技術反復項目はあるが、RNA側sampleとの厳密な1:1対応はこの資料単独では証明できない。原本・個別参加者情報をrepositoryに含めない。P7.8はGDCの試料識別子lookupの提供元・公開状態・サイズ・利用条件、RNA側metadataの必要性を公開Web情報だけで調査する案。追加ファイル取得・試料選定・解析・公開は含まず、取得前には対象を具体化して別途ユーザーの明示許可を得る。A・B計画監査を要する。

**P7.8完了・P7.9案（C判断、2026-11-29）:** A・Bが公開情報調査を独立監査しGO。公式lookupの現行容量・アクセス区分・再配布条件、RNAとATACの厳密な検体対応は未確定。次の案はユーザーの明示許可を前提に公式lookup TXT 1件を最大5 MBでローカル取得し列構造とATAC側ID対応の利用可能性を確認する。取得方式はA・B監査を要する。対象・保存先・停止条件は`docs/phase7_tcga_lookup_public_review.md`参照。RNAとの照合、追加ファイル、count、解析、採用、公開は含まない。

**P7.9完了・P7.10案（C判断、2026-11-29）:** ユーザー許可を得て公式lookup 1件をローカル取得し、A・B独立監査GO。5列796行の識別子の重複は患者数や独立試料数・RNAとの一致を確定しない。詳細は`docs/phase7_tcga_lookup_public_review.md`参照。P7.10はRNA試料由来・識別子階層・公開metadataの項目とアクセス条件について静的公開資料を調べ、取得前の照合案を作る。A・B計画監査を要する。追加ファイルやlive API試料metadata取得、個別照合、症例選択、実count、解析、公開は含まず別途許可が必要。

**P7.10完了・P7.11案（C判断、2026-11-29）:** 静的公開資料検索の一部を事前GO受領前に行った逸脱を記録し、A・Bの事後再監査GO。Cは是正後完了と判断。P7.11はGDC公式APIへの公開RNA STAR countsファイル集計件数だけの照会1回を具体化し、A・B事前監査とユーザー明示許可を得る案。個別ID、属性、ファイル本体取得、個別照合、試料選定、解析、公開は含まない。経緯と再発防止は`docs/phase7_rna_metadata_public_review.md`参照。

**P7.11完了・P7.12案（C判断、2026-11-29）:** ユーザー許可後、指定5条件の公開RNA発現定量ファイル数を1回照会し198件。A・BのGOは主担当報告に基づく解釈で通信や応答を独立検証していない。Cは限定的照会として完了判断。P7.12はRNA側metadataの最小取得案と試料由来確認方法を具体化し、A・B事前GOと別途ユーザー明示許可を得る。実際の追加取得・個別照合・解析・公開は含まない。

**P7.12完了・P7.13案（C判断、2026-11-29）:** ユーザー許可のもとmetadataを一時受信・メモリ集計し、198ファイル全てでassociated_entities配列1要素。A・BのGOは主担当報告に基づく解釈で通信・応答を独立検証していない。関連先の種別・直接由来・RNA/ATAC対応は未確認。次はA・B事前GO後に公開静的仕様のみで関連の意味を調べる。個別metadata再取得・個別照合・実データ取得・解析・公開は別途明示許可が必要。

**P7.13完了・P7.14案（C判断、2026-11-29）:** GDC静的資料でファイル関連項目と一般的なRNA由来の階層を確認。各STAR出力の直接由来と対応の完全性は未証明。A・B文書監査GO、C完了判断。次は最小限の照合計画を作りA・B監査、キーや正当な関連を定義できない場合は実行不可。実際の個別metadata取得・lookup読込・照合・解析には別途明示許可が必要。

**P7.14完了・P7.15案（C判断、2026-11-29）:** 照合キーと直接由来の公式根拠が不足し、照合実行不可の暫定計画としてA・B文書GO、C完了判断。次は既存の公開仕様・目的から生物学的対応単位と必要な証拠・停止条件を設計する。新規取得・lookup読込・個別照合・解析・公開なし。照合の根拠不十分なまま実行許可は求めない。

**P7.15完了・P7.16案（C判断、2026-11-29）:** 対応する材料と独立反復を区別した設計メモを作成。B初回条件付きNO-GOを修正後A・B GO、C完了判断。次はRNA/ATAC各々から採取単位までの根拠経路と不足の整理。新規資料アクセスにはA・B事前GO、データ取得・lookup読込・個別照合は含まない。

**P7.16完了・P7.17案（C判断、2026-11-29）:** 既知資料だけで双方の由来経路と欠落を整理しA・B文書GO。Cは経路表として完了判断、実際の照合は未承認。次はATAC lookupのaliquot識別子から採取sampleをたどる関係に対象を絞り、GDC公式仕様・データ辞書の静的説明を調査する。A・B事前GOが必要。未解消なら未確認を維持し候補再評価をCに委ねる。個別データ取得・lookup読込・照合・解析は含まない。

**P7.17完了・P7.18案（C判断、2026-11-29）:** TCGA barcodeの一般階層は確認できたがlookup値の形式・ATAC測定由来は未確認。A・B文書GO、C完了判断。既存候補は不適合と確定しない。次はA・B事前GO後、代替候補2〜3件以内の原著・公式公開説明を机上評価し、対応、独立反復、データ形式・アクセス、照合根拠を明記/不明で整理。個別metadata・実データ取得・照合・解析は含まず、候補採用にはC判断が必要。

**P7.18完了・P7.19案（C判断、2026-11-29）:** 最大3候補を机上比較しA・B文書GO、C完了判断。甲状腺がんGSE162515は組織分取と群別測定数の原著記載から追加調査候補だが、ATAC raw count・対応ペア数・利用条件は未確認。次はA・B事前GO後、同候補の原著とGEO公開説明だけで必要事項を調査。既存TCGAからの切替はユーザーの明示選択が必要。個別metadata・実データ取得・照合・解析は含まない。

**P7.19完了・P7.20案（C判断、2026-11-29）:** 原著・GEO公開表示の保存検索結果で甲状腺候補を調査。A GO、B初回条件付きNO-GOを修正して再GO、C完了判断。ATAC raw peak counts・独立対応ペア数・利用条件は未確認。次は既存調査のみでTCGAと甲状腺候補の不足証拠・確認方法・代替とコストを比較し、A・B監査。新規検索・取得・照合・解析なし、候補切替はユーザーの明示選択が必要。

**P7.20完了・P7.21案（C判断、2026-11-29）:** 候補の不足証拠・確認手段・負担を比較しA・B文書GO、C完了判断。ユーザー指定のTCGAを優先し、切替を求めない。次はA・B事前GO後、TCGA ATAC lookupの列定義・作成方法・実測定との関係を公式配布元と原著Methods等の静的資料で限定調査。個別metadata/API・lookup読込・照合・解析は行わない。根拠不足なら照合不可を維持してユーザーへ報告。

**P7.21完了・P7.22案（C判断、2026-11-29）:** GDC公式lookup掲載と原著本文を調査。原著はATACの期待ドナーをgenotypeで確認し373 donorにmatched RNA/ATACがあると報告するが、lookup列の由来や同一sample/portionは未確定。A・B文書GO、C完了判断。原著の補助資料DOCX 1件のみの取得・方法説明確認案を具体化し、A・B事前監査とユーザーの別途許可を得る。データ取得・個別照合・解析・公開は含まない。

**P7.22限定作業完了（C判断、2026-11-29）:** 合成DOCX17テスト成功、A・Bは合成限定GO。原著本文・一覧からは小さい別添に必要な方法があるとの明記を確認できず、A・Bは主担当報告に基づき文案GO。約404 MBの補助資料取得・実処理はA・B非GOで未準備。Cは同種の探索・試作を保留し、既に手元に補助資料があるかをユーザーに確認する判断。実資料・個別照合・解析は未実施。

**原著方法の直接確認（C判断、2026-11-29）:** ユーザーが用意した補助DOCXを明示指示により読取。RNAの原発腫瘍raw HTSeq countsをATACのTCGA case IDに対応させ、RNA複数ファイルがある11 caseではカウント合算したと原著は記載。ATAC技術反復は同一試料から別核・別反応と説明し、クラスタリング等ではlog2平均した。A・B独立確認GO。case一致は患者単位であり同一sample/portionの証明ではない。Cは原著結果の再現可能性を評価する目的に限りP7.15以前の同一採取単位必須の作業基準を見直し、患者単位として検証する計画を提案。過去の判断は履歴として残す。無条件の合算/平均や個別照合・取得・解析を承認するものではない。

**患者単位検証計画完了（C判断、2026-11-29）:** 患者、試料、反復、HTSeq/STAR差、群と独立性、不明時停止を記録。A・Bは実行不可の枠組み文書としてGO、C完了判断。次はA・B事前GO後、ユーザーが閲覧を許可した原著DOCXの未確認の方法・表説明からATAC profile/カウント行列の識別子とcaseをつなぐ方法を調べる。個別ID出力・lookup読込・照合・新規資料取得・解析は行わない。

**原著ATAC方法の限定確認完了（C判断、2026-11-29）:** 同一sampleの別核・別反応を技術反復とし、log2平均や同一caseのsample平均が原著の異なる解析目的で用いられた。lookup各列の作成・個別変換は今回の範囲に見つからず。A・B解釈GO（Aの独立確認は一部限定）、C完了判断。次はA・B事前GO後、GDCの静的公式仕様でRNA fileとcase/sample/primary tumorの関連の意味と直接由来の限界を調査。個別API・lookup読込・取得・照合・解析なし。

**RNA由来公式仕様調査完了（C判断、2026-11-29）:** cases endpointではcaseの複数aliquotが返りうる。submitted readsの一般モデルから現行STAR出力の一意な由来は保証されない。旧sample_typeの辞書廃止と過去例の相違を記録。A・B文案GO、C完了判断。次は一時的RNA metadataからfile→関連entity→case/sample/primary tumorの明示状況を集計する具体案を準備し、A・B/C判断・ユーザー明示許可を得る。実API・lookup読込・照合・count取得・解析なし。直接関係を示すfieldsを設計できなければ実行しない。

**患者ID候補照合の実現可能性判断（C判断、2026-11-29）:** A・Bは同一case重複候補数の探索自体は有用としたが、ATAC profile→lookup→caseとRNA file→caseの正当な対応・識別体系の根拠が不足し、現状の実照合は双方NO-GO。Cは個別照合・重複候補数の算出を停止し、ユーザーに対応方法を説明する公式資料・manifest等の有無を確認する判断。TCGAを不適合と確定せず、候補変更はユーザーが選択する。

**GSE167488利用可否の確認（ユーザー明示選択、C判断、2026-11-29）:** 代替への切替と事前の利用可否確認をユーザーが指示。原著は3患者の正常/腫瘍組織をRNA/ATAC測定用に分割したと記載し、GEOは双方のcount matrixを掲載。ただし現行RNA/ATAC通常差次解析は `~condition` で患者差を含まず、対応デザインに基づく解析として無条件に扱えない。Cは実装変更前に原著の解析設計・比較方向・直接報告anchorを公開本文で限定調査する判断。A・B事前GOが必要。実ファイル取得・照合・解析・他Phaseの実装は含まず、データ構造の取得確認には条件を具体化した別途ユーザー明示許可が必要。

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
