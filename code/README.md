# Code

`TFG_jetclass_DNN.ipynb` contains the implementation of the classification pipeline:

1. Inspection of the ROOT branches
2. Reading and feature extraction from JetClass files
3. Normalisation with `StandardScaler`
4. Definition, compilation and training of the final DNN (3 hidden layers × 40 neurons, ReLU, Dropout 0.5)
5. Evaluation on the training and test sets

**Before running:** set `dir_entreno`, `dir_val` and `dir_test` to the folders that contain your JetClass `.root` files.

The notebook was reconstructed from the code printed in the thesis report, with minor fixes to make it run (see the notes at the top of the notebook).
