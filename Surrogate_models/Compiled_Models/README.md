# MATLAB Model Comparison Package

Modular MATLAB versions of the rebar-area surrogate models with full custom `dlarray`/`graphAttention`/`SemanticAttention` training loops.

## Folder layout (under `DATASET_DIR`)

| Folder | Contents |
|--------|----------|
| `GAT/` | `gat_<sheet>_seed<seed>.mat` |
| `GCN/` | `gcn_<sheet>_seed<seed>.mat` |
| `HAN/` | `han_original_<sheet>_seed<seed>.mat` |
| `GAT_HAN/` | `han_gat_<sheet>_seed<seed>.mat` |
| `SeqGAT/` | `seqgat_<sheet>_seed<seed>.mat` |
| `MLP/` | `mlp_total_*.mat`, `mlp_two_*.mat`, `mlp_2out_*.mat` |
| `TE/` | `te_total_*.mat`, `te_two_*.mat`, `te_multi_*.mat` |
| `XGBoost_As/` | Pretrained XGBoost models (`xgboost_model_<sheet>_As.json` + scalers) |

## Usage

1. Edit the `DATA_DIR`, `DATASET_DIR` and `SHEET` variables at the top of `main_compare_models.m`.
2. Run `main_compare_models`.
3. Results (both metric groups) are printed and saved as a CSV next to the Excel file.
4. Trained models and scalers are written to the folders listed above.

## Notes

- HAN Original and GAT-HAN look for the pretrained XGBoost in `XGBoost_As/` for class routing.
- GAT-HAN and SeqGAT look for the previously saved GAT model in `GAT/` for absolute-area scaling.
- All metrics are computed on the real (denormalized) rebar areas.