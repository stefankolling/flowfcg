"""FlowFcg: predict the FcγRIIIa-V158F genotype from flow cytometry density plots.

Modules, in the order the pipeline uses them:

- preprocess     FlowJo PDF export -> one image per sample, labelled with its genotype
- build_dataset  chosen images -> pseudonymised archive + metadata table + train/test split
- data_setup     archive + metadata -> PyTorch datasets and dataloaders
- model_builder  the CNNs (FcgCnn, TinyVGG) and the image transform
- engine         training and evaluation loops
- train          train on the training split, evaluate once on the test split
- cross_validate repeated, patient-level, stratified k-fold cross-validation
- predict        classify new images with a saved model
- utils          seeding, saving, confidence intervals
"""
