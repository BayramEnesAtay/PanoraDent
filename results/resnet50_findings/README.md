# ResNet50 tooth-crop multi-label classification

The classifier learns four independently labelled findings from tooth crops. It uses ImageNet-pretrained ResNet50, a four-logit output, weighted BCE, and the original panorama split assignments. Training counts were 6,873 crops, validation 1,500, and test 1,254. The best validation macro AP was selected at epoch 32.

| Metric | Validation | Test |
| --- | ---: | ---: |
| Macro AP | 69.88% | 65.53% |
| Macro precision | 72.02% | 74.39% |
| Macro recall | 67.23% | 55.85% |
| Macro F1 | 69.26% | 61.69% |

The validation F1-selected thresholds are recorded in thresholds_val.json: impacted 0.40, caries 0.50, periapical lesion 0.90, and deep caries 0.30. The test evaluation uses these fixed thresholds. These classification scores use the prepared tooth crops; the [full-panorama pipeline evaluation](../end_to_end_findings/) uses predicted tooth localization and FDI and is reported separately.
