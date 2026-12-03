# Data and model licences used by detector v4

| Item | Source | Licence | Used for | Attribution / obligations |
|---|---|---|---|---|
| Public synthetic warehouse dataset (S9) | v2 COCO frames (revision `d5b88d3a…`) | [Third-party notices](../../../../docs/THIRD_PARTY_NOTICES.md) | training (34 runs), selection (8 runs) | preserve the source credit and license notice |
| Public synthetic multi-camera dataset (S21) | Warehouse camera frames | [Third-party notices](../../../../docs/THIRD_PARTY_NOTICES.md) | training (Warehouse_000/002/004/006/008/009), selection (012–016), re-used test (010/018/019/022) | preserve the source credit and describe changes (frames resized to 640×360, tiny boxes grey-filled) |
| LOCO v1 (Logistics Objects in Context) | github.com/tum-fml/loco; 5,097 annotated images fetched by v3 (`detector-v3/data/loco`) | CC0-1.0 (public-domain dedication) | training (subsets 1, 2, 4, 5 except validation sessions), selection (3 sessions), test (subset 3) | none required; the authors ask for citation: Mayershofer, Holm, Molter, Fottner, "LOCO: Logistics Objects in Context", ICMLA 2020 |
| keremberke/forklift-object-detection | Hugging Face dataset, revision `2c0f4e8e9085f3079b80137e780aab0e54936cfc`; mirror of Roboflow Universe "forklift-dsitv" v1 by Mohamed Traore (2022), images originally from images.cv | CC BY 4.0 (stated in the Roboflow export and in every image's COCO licence field) | training (train 295), selection (valid 84), test (test 42) | attribution required in any redistribution or derived-model documentation: "Forklift Dataset, Mohamed Traore, Roboflow Universe, https://universe.roboflow.com/mohamed-traore-2ekkp/forklift-dsitv, CC BY 4.0"; indicate changes (ignore regions grey-filled in training copies) |
| YOLOX code | Megvii-BaseDetection/YOLOX, commit `6ddff4824372906469a7fae2dc3206c7aa4bbaee` (`<study>/compact-detector/YOLOX`) | Apache-2.0 | model definition, SimOTA loss, transforms | keep the Apache-2.0 licence and NOTICE with redistributed code |
| YOLOX-tiny COCO checkpoint | YOLOX release 0.1.1rc0 `yolox_tiny.pth`, sha256 `9de513de589ac98bb92d3bca53b5af7b9acfa9b0bacb831f7999d0f7afaee8f0` | Apache-2.0 | initialisation of arm T | as above |
| YOLOX-s COCO checkpoint | YOLOX release 0.1.1rc0 `yolox_s.pth`, sha256 `f55ded7181e1b0c13285c56e7790b8f0e8f8db590fe4edb37f0b7f345c913a30` | Apache-2.0 | initialisation of arm S | as above |
| YOLOX-L COCO checkpoint | YOLOX release 0.1.1rc0 `yolox_l.pth`, sha256 `1e6b7fa6240375370b2a8a8eab9066b3cdd43fd1d0bfa8d2027fd3a51def2917` | Apache-2.0 | person pseudo-labels (teacher) on LOCO training/validation sites and keremberke train/valid | as above |

Notes

- COCO-pretrained checkpoints were trained by their authors on MS COCO; COCO annotations are CC BY 4.0 and its images carry their Flickr licences. We use only the released weights, as v1–v3 did.
- The released v4 weights retain attribution for S21 and the keremberke images. See [third-party notices](../../../../docs/THIRD_PARTY_NOTICES.md). LOCO adds no attribution obligation.
