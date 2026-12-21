# Encoder-DNN for Pollutant--Oxidant Reaction Rate Prediction

## Overview

This repository implements a Transformer encoder--DNN model to predict
second-order reaction rate constants (`log k`) for pollutant--oxidant
reactions in aqueous oxidation systems. Tokenized pollutant and oxidant
sequences, together with pH, are encoded and used for regression.

## Workflow

1.  Prepare tokenized molecular inputs and corresponding `log k` and pH
    values for the training, validation, and test sets.
2.  Train the Transformer encoder--DNN model, optionally initializing
    the encoder from a pretrained checkpoint.
3.  Select the checkpoint with the lowest validation RMSE and evaluate
    it on the independent test set.
4.  Export predictions and evaluation metrics.

## Input Data

Place the following six UTF-8 text files in the directory specified by
`DATA_DIR`:

``` text
src-train.txt    tgt-train.txt
src-val.txt      tgt-val.txt
src-test.txt     tgt-test.txt
```

## Installation

Python <= 3.8 is required.

## Outputs

The workflow exports sample-level predictions and evaluation metrics.
