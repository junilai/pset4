"""Contrato operativo versionado de la entrega compartida del PSet 3."""

MODELO = "ecu911-t3-modelo"
EXPERIMENTO = "ecu911-demanda-alta"
HORIZONTE = 3
UMBRAL_ORIGINAL = 0.14057
CORTE_HISTORICO = "2026-08-31"
INICIO_REPLAY = "2026-03-01"
FIN_TRAIN_PSET3 = "2026-02-28"
RUN_PSET3 = "8ef2ae5e31c94cdd856e635b91acf08f"
SHA_PSET3 = "ff042a2e8d3bbef0555c5658f546f3a44b59df069d415b102ea13e91cb5a6c90"
PR_AUC_CV = 0.18524
DESV_CV = 0.05383
GOLD = ("ECU911.GOLD.FCT_EMERGENCIAS_CANTON_DIA", "ECU911.GOLD.DIM_CANTON", "ECU911.GOLD.DIM_FECHA")
HGB_PARAMS = {
    "max_iter": 354,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 175,
    "max_features": 0.4084193680024111,
    "learning_rate": 0.05156651448967725,
    "l2_regularization": 0.07078660665422662,
    "random_state": 42,
}
