# Phase 7 P7.5: 公開資料による検証候補の比較

- 調査日: 2026-11-29（America/New_York）。各Webページは変わり得るため、後日取得する前に再確認する。
- 対象とした記録の版: GSE74246はGEO表示の最終更新2019-05-15。ENCODE方針はNHGRIが現行と表示する2014年以降の方針。その他は各リンク先の閲覧時点の公開版で、データファイルの版・checksumは未確認。
- GEOのGSE74912・GSE74246・GEO免責ページは、2026-11-29に直接開こうとした際reCAPTCHAで本文を取得できなかった。GEO記載の件数・更新日・ファイル一覧と免責は検索エンジンに保存された公式ページの表示に基づく暫定情報であり、次回、元ページの直接閲覧が可能になった際に再確認する。検索表示の元ページ収集日時は各結果によって異なる。
- 範囲: 公開論文・公開カタログ・公開利用方針の閲覧のみ。候補の本採用、研究用データや補助ファイルのダウンロード、実解析、fixture作成、HOMER、公開・再配布はしていない。
- 判定: **適格**は必要条件を一次資料で確認済み、**不適格**は現行契約に抵触、**未確定**は必要な証拠が不足。公開されていることと利用・再配布の権利確認、ユーザーによる作業許可は別である。

## 比較結果

| 候補 | 現時点の判定 | 確認できた点 | 主要な未確認・制約 |
| --- | --- | --- | --- |
| Corcesらの造血細胞データ: ATAC [GSE74912](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE74912)、RNA [GSE74246](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE74246) | **現行の原著座標のままでは不適格** | 原著はATAC・RNAのcount matrixを提供し、正常造血細胞の複数ドナーを報告。GSE74246はRNA 81 samplesとcount fileを掲載。 | 原著の解析座標は**hg19**で、現計画のhg38/mm10と合わない。別の対応build版があるか未確認。暗黙のliftoverはしない。対象2群の各3以上の独立した1:1対応、countの中身、ID・版・再配布権も未確認。 |
| [ENCODE](https://www.encodeproject.org/) | **未確定** | ENCODEは多種のRNA/ATAC実験を提供し、NHGRIは公開されたデータの外部利用方針と出典の明示を記載。 | 具体的な候補のaccession、同一biosampleに基づく1:1対応、2群の各3以上の独立した反復、未正規化count、座標build、原著anchor、ファイルサイズ・再配布条件は未確認。単なる同じ組織・細胞種や同一ドナーだけでは同一biosampleと判断しない。 |
| [TCGA ATAC atlas](https://gdc.cancer.gov/about-data/publications/ATACseq-AWG) | **未確定** | 原著は23がん種の腫瘍410試料・404ドナーのATACを報告し、GDCはraw ATAC insertion count matrixを掲載。GDC RNA pipelineはGRCh38の遺伝子read countを生成する。 | 指定する2群それぞれについて、独立した3人以上とRNA/ATACの同一biosample 1:1対応、ATAC提供物のbuild/annotation版、実際に使えるcountの形式・アクセス区分、論文の対応する方向付きanchor、サイズ・再配布可否は未確認。386試料からの技術反復を独立患者と数えない。 |

### 根拠と解釈

1. [Corcesら2016原著](https://pmc.ncbi.nlm.nih.gov/articles/PMC5042844/)は解析座標がhg19と記載する。13種の正常造血細胞に複数のドナーを含むが、本文の集計のみでは、特定2群の各RNAとATACが同一biosampleに由来することや、各群3組の厳密な対応は確定できない。原著は両count matrixをGSE74912にあると記載する一方、[GEO親シリーズGSE75384](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE75384)の検索表示はATACをGSE74912、RNAをGSE74246に分類しており、ファイルの実内容・対応は未確認。原著の図4e–gにはGATA1/PAX5の発現とmotif accessibilityの関連があるが、本計画が必要とする特定contrastの方向付きpeak–gene anchorとは確認できていない。GEOのATACページは直接表示時にreCAPTCHAとなり、詳細を独立に再確認できなかった。
2. [GEO免責](https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html)はNCBI自体はGEOデータへの制限を設けない一方、提出者等の権利を判断せず、無制限の利用・再配布許可を保証しないと説明する。原著本文の利用条件と研究データの権利を混同しない。
3. [NHGRIのENCODE方針](https://www.genome.gov/fr/node/26311)は公開データの利用・発表と、ENCODEや生成者・accessionの引用について説明する。個別のデータファイルや派生物の再配布条件まで確認したことを意味しない。[ENCODEの一例](https://www.encodeproject.org/reference-epigenomes/ENCSR248SXA/)はATAC/RNAを列挙するが、具体的な対応や解析条件を本調査では確定できていない。個別ページのアクセスが拒否された箇所は未確認とした。
4. [TCGA ATAC原著](https://pmc.ncbi.nlm.nih.gov/articles/PMC6408149/)は410試料・404ドナーと技術反復を区別し、図5Aの解析ではRNAとATACが対応した373ドナーを報告する。これは特定contrastにおける各群の独立数と厳密な同一biosample対応を自動的に保証しない。図5のpeak–gene相関も特定2群間の両測定の方向付きanchorとは限らない。[GDC公開ページ](https://gdc.cancer.gov/about-data/publications/ATACseq-AWG)にはopen/controlled accessの両方とATAC raw count matrixが掲載される。各具体ファイルの権利・アクセス区分は採用前に確認する。[GDC RNA pipeline](https://docs.gdc.cancer.gov/Data/Bioinformatics_Pipelines/Expression_mRNA_Pipeline/)はGRCh38を用いたSTAR raw read countsを説明するが、候補の個別試料との対応は未確認。
5. [GDCアクセス方針](https://docs.gdc.cancer.gov/Encyclopedia/pages/Data_Access_Policy/)はopen data利用時の出典明示等を示し、[controlled access説明](https://docs.gdc.cancer.gov/Encyclopedia/pages/Controlled_Access/)は制限付きデータにdbGaPへの申請が必要とする。open accessは自由な再配布や、個別ファイルを今回使う許可を自動的に意味しない。
6. ENCODEの[例示ページ](https://www.encodeproject.org/reference-epigenomes/ENCSR248SXA/)の検索エンジン保存表示では、ATAC実験ENCSR032HKEとRNA実験ENCSR867YNVのdonor IDが異なる。同じreference epigenomeの一覧にあることを1:1対応の根拠にはできない。これはその例についての確認で、ENCODE全体の不適格を意味しない。直接再取得は405のため表示時点の差異は未確認。

## 実行前の検証計画（未実施）

1. 公開メタデータ・原著を根拠に、同一biosampleの厳密なRNA/ATAC 1:1対応と、各比較群で少なくとも3組の独立した生物学的試料を確認する。技術反復、同一ドナーの別試料、同一細胞種のみの一致を区別する。
2. 1つの主比較のreference/test方向、hg38/mm10と同一reference release、未正規化RNA/ATAC count・ID・座標形式・前処理、共変量やバッチの制約を結果を見る前に固定する。根拠が不十分なら候補を採用しない。
3. 原著で直接報告されたRNA方向anchorとATAC/peak–gene方向anchorを各1件以上、canonical ID・測定内容・方向・図表位置とともに事前に固定する。TFは直接報告された場合だけ記録する。現時点で具体的anchorは未確定。
4. データの利用・再配布条件、具体的な取得元・ファイル・容量・保存先・処理方法・外部通信の有無を確認し、**本採用・取得・ローカル処理の前にユーザーの明示許可を得る**。再配布やcommitは別途許可を得る。現時点で容量・保存先・権利の確定はできていない。
5. 許可後も結果依存のサンプル・行選択を避け、固定protocol・入力hash・実行後manifest・再現手順を作成し、独立監査を受ける。actual protocolや実データはこの調査では作らない。

## 監査と判断

- A・B文書最終監査GO。Bが指摘したGEOページの検索保存表示依存を明記し、再監査を受けた。
- C判断: P7.5の予備比較は完了。現時点で本採用候補はなく、適格性・権利・実行可能性の証明は未完了。TCGA ATAC atlasは373ドナーの対応データの報告と公式raw count掲載を根拠に、**公開資料の追加調査を優先する対象**とする。これは候補の本採用や同一biosample・再配布権の確認を意味しない。ENCODEの特定の組合せは未確認、hg19版GSE74912は現行の条件に不適合。対応buildの別版については未確認。
- 次のP7.6はTCGAの公開Web資料・metadataに限る詳細調査。特定2群と各群3以上の独立biosample 1:1対応、build・count、方向付きanchor、公開状態、ファイルサイズ・利用条件を確認し、根拠がない項目は未確認として記録する。研究用データや補助ファイルの取得・解析・実protocol固定・候補の本採用は含めない。採用・取得・ローカル処理は対象・容量・保存先・処理・利用条件・再配布有無を具体化後、ユーザーの明示許可を得る。
