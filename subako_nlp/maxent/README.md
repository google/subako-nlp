# MaxEnt

This is a collection of libraries for efficient training and inference of
categorical MaxEnt models (multinomial log-linear classifiers with categorical
features).

Such models are common in NLP, and are used for tasks such as variant selection
and homograph resolution.

This framework has special support for multi-model classifiers:

1.  Training is parallelized per-model, resulting in faster training.
2.  Trained models share string storage. As a result, the model file is smaller
    and loads faster.
3.  Various training statistics are collected per model and as aggregates,
    simplifying analysis.

## Background

Model training is implemented in `subako_nlp/maxent/training/maxent_trainer.cc`.

The library implements FTRL-MaxEnt (see the original paper,
["Ad Click Prediction: a View from the Trenches"][FTRLPaper]) and is mostly
equivalent[^1] to the [TensorFlow implementation][TensorFlowFTRL].

## Usage

For a working demo of feature extraction and training, see
`subako_nlp/maxent/examples`.

### Features

MaxEnt only supports categorical features. The first step in building a MaxEnt
model is defining a feature extractor. A feature extractor produces a vector of
features from input.

A feature extractor returns a vector of [`MaxEntFeatureVariant`], a union type
for MaxEnt features.

A [`MaxEntFeatureVariant`] can be one of:

1.  [`MaxEntFeature`] - the default feature type. It does not own any data and
    uses `string_view` internally. The backing storage for these features must
    outlive the features.
2.  [`OwnedMaxEntFeature`] - like the above, but owns its string data.

Features can be constructed from a list of `{type, value}` pairs:

```c++
// `MaxEntFeature` is aggregate-initialized:
auto mood = MaxEntFeature{{{"MOOD", "happy"}}};
auto energy = MaxEntFeature{{{"ENERGY", "high"}}};

// `OwnedMaxEntFeature` uses a constructor:
auto syllable = OwnedMaxEntFeature({{"SYLLABLE", word.GetFirstSyllable()}});
auto phonemes = OwnedMaxEntFeature({{"PHONEMES", word.PhonemesToString()}});
```

Cross-features can be constructed from other features:

```c++
auto mood_x_energy = MakeMaxEntFeature({mood, energy});
auto syllable_x_phonems = OwnedMaxEntFeature({syllable, phonemes});
```

A feature extractor should return a vector of [`MaxEntFeatureVariant`] or one of
its concrete members, e.g.:

```c++
std::vector<MaxEntFeature> ExtractFeatures(const MyThing &my_thing);
```

It is *not* necessary to always return the same number of features.

#### Feature engineering

Every distinct `{type, value}` pair will have its own weight per output class in
the trained model (features with 0 weight are skipped). At inference, the
weights of the matching features and the class bias for each class are summed
and we pick the result with the highest sum.

Good features are crucial for building an accurate MaxEnt model. Use intuition
and domain knowledge to decide what the features should be and try various
combinations.

It is important to avoid redundant feature values. If the value of one feature
is sometimes implied by another feature, only return one of them. Otherwise, the
model's regularization won't have a preference for either one and will include
both. This will increase the model in size but will also reduce accuracy.

### Training

Now that you have your feature extractor, you can produce the training data that
can be used by MaxEnt to train your model(s).

For training, use `TrainMaxEntClassifier`. `TrainMaxEntClassifier` accepts a
list of `{model name, examples}` pairs and returns the training result:
populated flatbuffer builders for the model and the debug model data, and some
metrics.

Examples with empty `label` are ignored.

It is likely that at inference time you will need your feature extractor
configuration as well. It is best to store everything you need for inference in
a single FlatBuffer to avoid confusion later on.

## Inference

Construct a [`MaxEntClassifier`] from `MaxEntClassifier` data above and call
`Classify` or `GetDiagnostics`.

Note that the classifier methods accept only vectors of `MaxEntFeature`. If you
have a vector of `MaxEntFeatureVariant` instead, you can convert it like this:

```c++
const auto features = AsMaxEntFeatures(feature_variants);
// `feature_variants` must outlive `features`.
```

## Tools

See `subako_nlp/maxent/tools` for dataset analysis utilities.

[^1]: Known differences:

    1.  The TensorFlow implementation may have lower internal math accuracy when
        training.
    2.  TensorFlow has 2 different implementations of FTRL (v1 and v2), and this
        is more like TF's v2.
[`MaxEntFeature`]: maxent_feature.h
[`OwnedMaxEntFeature`]: maxent_feature.h
[`MaxEntFeatureVariant`]: maxent_feature.h
[`MaxEntClassifier`]: maxent_classifier.h
[FTRLPaper]: https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/41159.pdf
[TensorFlowFTRL]: https://github.com/tensorflow/tensorflow/blob/master/tensorflow/core/kernels/training_ops.cc
