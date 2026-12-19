# FlowFcg dataset

87 flow cytometry density plots, one per subject, each labelled with the subject's
FcγRIIIa-V158F genotype (FF, VF or VV).

| | Healthy donors (H) | Patients (P) | Total |
|---|---:|---:|---:|
| FF | 15 | 20 | 35 |
| VF | 15 | 20 | 35 |
| VV | 9 | 8 | 17 |
| **Subjects** | **39** | **48** | **87** |
| of which test split | 8 | 10 | 18 |

## Where the data come from

The measurements are those of the publication
[Schiele, Kolling et al., Cells 2025, 14(1), 32](https://doi.org/10.3390/cells14010032),
which describes the assay in full. In short:

- **Subjects:** healthy blood donors and patients with colorectal cancer treated in the
  phase II trial FIRE-6 (EudraCT 2018-002010-12). The dataset includes every patient with
  both a density plot and a PCR reference genotype: 48. Two further patients have plots
  but no reference genotype and are left out. For other trial patients, no blood samples
  ever reached the laboratory: they were lost in the post or never shipped.
- **Staining:** NK cells (CD3⁻CD14⁻CD56⁺) stained with two anti-CD16 clones. MEM154
  binds the 158V variant strongly and barely binds 158F. LNK16 binds both. Their ratio
  separates the three genotypes.
- **Acquisition:** CytoFLEX LX (Beckman Coulter), CytExpert 2.4. Analysis in FlowJo 10.8.1.
- **Image:** the MEM154 vs LNK16 ("ML") density plot of NK cells, exported from a FlowJo
  layout without axes, one plot per page (see the main README, step 1).
- **Reference genotype:** PCR with high-resolution melting analysis of the G559T SNP.
- **Time point:** patients gave blood at several therapy cycles. C1 = before therapy,
  C2 = after one cycle, C5 = after four cycles of FOLFIRI + cetuximab, and C6 = after one
  further cycle that also contained avelumab. Donors were measured once (C1). For every
  subject, the image used is the measurement with the best raw-data quality, as judged
  during acquisition, before any classification was run.

## Files

- `fcg-ff-vf-vv.zip`: the images, as `fcg-ff-vf-vv/images/<genotype>/<subject>-<timepoint>-<genotype>.jpg`
  (JPEG; 1031 px square for patients, 1038 px for donors, from two FlowJo export batches;
  the model resizes all of them to 64 px).
- `metadata.csv`: one row per image.

| Column | Meaning |
|---|---|
| `image` | path inside the extracted archive |
| `subject` | pseudonym: `H` (healthy donor) or `P` (patient) and a random number from 100 to 999 |
| `group` | `H` or `P` |
| `timepoint` | therapy cycle of the measurement (`C1`, `C2`, `C5`, `C6`) |
| `genotype` | `FF`, `VF` or `VV` (PCR reference) |
| `split` | `train` (69 subjects) or `test` (18 subjects) |

## Train/test split

The split was made once, by subject, before any model was trained, with about 20 % of
each genotype in the test set: 7 FF, 7 VF and 4 VV. No subject has images on
both sides.

## Pseudonymisation

The sample codes of the trial and the donors, the measurement dates and the study and
panel tags were removed from all file names. Each subject got a random pseudonym, so the
pseudonyms carry no information about the original codes. The JPEG files carry no
embedded metadata (only the JFIF header: no EXIF, no comments). The key linking
pseudonyms to sample codes is kept by the author and is not part of this repository.

## Terms of use

The images are shared so that the analysis in this repository can be reproduced. They
are **not** covered by the MIT licence of the code. If you use them, please cite the
publication above. For any other use, contact the author.
