# Data sources

The machine-readable catalogue is [`configs/data/sources.yaml`](../configs/data/sources.yaml). The pipeline reads licences from that file and writes them into the dataset card for each run. This page is the same table for readers.

A source marked `license_review_required` is refused until the run config sets `acknowledge_license: true`. OSCAR and CulturaX are in that group. They are not in the default mix ([`configs/data/open_bn.yaml`](../configs/data/open_bn.yaml)).

| id | Hub dataset | subset | licence as stated by the publisher | in default mix |
| --- | --- | --- | --- | --- |
| `wikipedia_bn` | [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) | `20231101.bn` | CC BY-SA 3.0 and GFDL, per the dataset card and [dumps.wikimedia.org/legal.html](https://dumps.wikimedia.org/legal.html). Share-alike applies. The card lists 143,069 articles. | yes |
| `indiccorp_v2_bn` | [ai4bharat/IndicCorpV2](https://huggingface.co/datasets/ai4bharat/IndicCorpV2) | `indiccorp_v2`, `data_dir=data/ben_Beng` | CC0, as stated by AI4Bharat on the dataset card. Confirm `data/ben_Beng` against the hub file tree before a full pull; the card's worked example uses `data/tel_Telu`. | yes |
| `sangraha_bn_verified` | [ai4bharat/sangraha](https://huggingface.co/datasets/ai4bharat/sangraha) | `data_dir=verified/ben` | CC BY 4.0, as declared on the dataset card. The synthetic split is not selected. The card lists about 10.6B verified Bengali tokens and about 30.0B Bengali tokens across splits. Those figures are the publisher's. | yes |
| `oscar_2301_bn` | [oscar-corpus/OSCAR-2301](https://huggingface.co/datasets/oscar-corpus/OSCAR-2301) | `bn` | Packaging, metadata, and annotations are CC0. OSCAR states that it does not hold copyright in the text, which comes from the November/December 2022 Common Crawl snapshot. Access is gated. | no |
| `culturax_bn` | [uonlp/CulturaX](https://huggingface.co/datasets/uonlp/CulturaX) | `bn` | Follows mC4 (ODC-By) and OSCAR, per the CulturaX card. Not a single permissive grant over the crawled text. The card's Bangla row lists 12,436,596 documents and 9.57B tokens under CulturaX's tokenizer. Access is gated. | no |

The CPU smoke fixture in `data/sample/` is original text written for tests. It is not one of these corpora. Its dataset card says so.
