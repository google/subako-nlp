# Structured Perceptron

A collection of C++ libraries for training, evaluation, quantization, and
inference of
[structured perceptrons](https://en.wikipedia.org/wiki/Structured_prediction#Structured_perceptron).

The library also provides a highly efficient memory-mappable model storage
format based on Elias-Fano encoding and flatbuffers.

The training optimizer, AROW + FOBOS, is based on the combined algorithms from
the following papers:

1.  [Training with "Adaptive Regularization of Weight Vectors", AROW](https://papers.nips.cc/paper/3848-adaptive-regularization-of-weight-vectors.pdf).
2.  [Stochastic Gradient Descent Training for L1-regularized Log-linear Models with Cumulative Penalty](http://www.aclweb.org/anthology/P/P09/P09-1054.pdf).
