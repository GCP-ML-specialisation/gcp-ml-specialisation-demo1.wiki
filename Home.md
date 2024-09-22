## Business Goals

### The Business Question
How can the analysis of Chicago taxi ride data and criminal activity data be used to optimise fare pricing strategies to enhance profitability while ensuring passenger safety?
### The Machine Learning Use Case
Create a machine learning model that analyses the relationship between taxi fare data, ride demand, and criminal activity to recommend optimal fare pricing strategies for different times and locations.
### How the Machine Learning Solution is Expected to Address the Business Question
The machine learning model can help taxi companies adjust fare prices dynamically based on the safety and demand of specific areas and times. By identifying safer and more profitable routes, taxi companies can maximise their revenue while providing safer travel options for passengers. This dynamic pricing strategy ensures competitive fares during low-risk times and areas, while higher fares can be applied during high-demand or higher-risk periods, balancing profitability and safety concerns.

## Data Exploration

We performed generalised data exploration to evaluate distribution of data first. For example we looked at the number of trips per weekday. It showed no particular change in number of trips from one day to another. Next we looked at the distribution of fare, tips and tip percentage. Finally, we built a correlation matrix to highlight any correlations between numerical features.

**Feature Selection Justification:**
* **Numerical Features** like trip distance, duration, and area crime rates were chosen based on their expected influence on tipping behavior (e.g., longer, safer trips leading to higher tips). While direct correlations may not fully capture these relationships, domain insights suggest they are relevant.
* **Categorical Features** (e.g., time of day, pickup/dropoff locations) capture spatial and temporal factors like wealthier areas and peak hours, which are often associated with higher tipping behavior. Though correlations might be weak, these features are likely to impact tipping through more complex interactions.
* **Payment Type and specific intersections** (cross-streets) affect tipping through behavioral patterns (e.g., card payments tend to encourage higher tips), even if such patterns are not immediately evident in a correlation matrix. Interactions between these features can reveal non-linear relationships that go beyond simple correlations

## Feature Engineering

**Feature engineering processes** were performed over several steps
* Reduced redundant columns
* Aggregated data by crime community areas
* **Numerical Features:** Features like trip distance, time, and other numeric inputs are scaled using z-score normalisation to handle differences in magnitude and ensure balanced feature scaling.
* **Categorical String Features:** Categorical variables (e.g., payment type, location) are transformed into one-hot encoded vectors, ensuring they are properly represented for model training. The code uses a vocabulary with out-of-vocabulary (OOV) buckets for unseen categories.
* **Missing Data Handling:** Missing values in both numerical and categorical features are filled with either 0 or an empty string (''), ensuring no missing data points impact the model.
* **Label Generation:** The label (high_tip) is generated based on whether the tip exceeds 20% of the fare, creating a binary classification task.

## Preprocessing and the data pipeline

We used the following preprocessing steps in our pipeline.
* Handle Missing Values
  * To ensure all missing values are handled consistently, avoiding issues with nulls in downstream ops
  * Scaling Numerical Features
* Standardise numerical values by scaling them to z-score.
  * To improve the performance of ML model sensitive to feature scaling.
* One-Hot Encoding Categorical Features (strings)
  * Allow categorical data to be represented in numerical format by first computing a vocabulary for each categorical feature, and then converting them into one- hot encoded vectors.
* One-Hot Encoding Categorical Features (numerical as strings)
  * Numerical vals are converted to strings, stripped of whitespace and then one-hot encoded in a similar manner to the categorical string features
* Binary Label Transformation
  * Convert target variable into a binary classification.

```python

def _make_one_hot(x, key):
  """Make a one-hot tensor to encode categorical features.
  Args:
    X: A dense tensor
    key: A string key for the feature in the input
  Returns:
    A dense one-hot tensor as a float list
  """
  integerized = tft.compute_and_apply_vocabulary(x,
          top_k=_VOCAB_SIZE,
          num_oov_buckets=_OOV_SIZE,
          vocab_filename=key, name=key)
  depth = (
      tft.experimental.get_vocabulary_size_by_name(key) + _OOV_SIZE)
  one_hot_encoded = tf.one_hot(
      integerized,
      depth=tf.cast(depth, tf.int32),
      on_value=1.0,
      off_value=0.0)
  return tf.reshape(one_hot_encoded, [-1, depth])


def _fill_in_missing(x):
  """Replace missing values in a SparseTensor.
  Fills in missing values of `x` with '' or 0, and converts to a dense tensor.
  Args:
    x: A `SparseTensor` of rank 2.  Its dense shape should have size at most 1
      in the second dimension.
  Returns:
    A rank 1 tensor where missing values of `x` have been filled in.
  """
  if not isinstance(x, tf.sparse.SparseTensor):
    return x

  default_value = '' if x.dtype == tf.string else 0
  return tf.squeeze(
      tf.sparse.to_dense(
          tf.SparseTensor(x.indices, x.values, [x.dense_shape[0], 1]),
          default_value),
      axis=1)


def preprocessing_fn(inputs):
  """tf.transform's callback function for preprocessing inputs.
  Args:
    inputs: map from feature keys to raw not-yet-transformed features.
  Returns:
    Map from string feature key to transformed feature operations.
  """
  outputs = {}
  for key in _NUMERICAL_FEATURES:
    # If sparse make it dense, setting nan's to 0 or '', and apply zscore.
    outputs[taxi_constants.t_name(key)] = tft.scale_to_z_score(
        _fill_in_missing(inputs[key]), name=key)

  #for key in _BUCKET_FEATURES:
  #  outputs[taxi_constants.t_name(key)] = tf.cast(tft.bucketize(
  #          _fill_in_missing(inputs[key]), _FEATURE_BUCKET_COUNT, name=key),
  #          dtype=tf.float32)

  for key in _CATEGORICAL_STRING_FEATURES:
    outputs[taxi_constants.t_name(key)] = _make_one_hot(_fill_in_missing(inputs[key]), key)

  for key in _CATEGORICAL_NUMERICAL_FEATURES:
    outputs[taxi_constants.t_name(key)] = _make_one_hot(tf.strings.strip(
        tf.strings.as_string(_fill_in_missing(inputs[key]))), key)

  # Was this passenger a big tipper?
  taxi_fare = _fill_in_missing(inputs[_FARE_KEY])
  tips = _fill_in_missing(inputs[_LABEL_KEY])
  outputs[_LABEL_KEY] = tf.where(
      tf.math.is_nan(taxi_fare),
      tf.cast(tf.zeros_like(taxi_fare), tf.int64),
      # Test if the tip was > 20% of the fare.
      tf.cast(
          tf.greater(tips, tf.multiply(taxi_fare, tf.constant(0.2))), tf.int64))

  return outputs

```
## Machine Learning model design and selection

**Model Selection Criteria**
1. Problem Type: Since the objective is to predict high tips for taxi trips, this is a binary classification problem.
2. Data Characteristics: The dataset includes both numerical and categorical features derived from taxi trip data.
3. Performance Metrics: Metrics such as accuracy, precision, recall, and F1 score are essential to evaluate model performance. Binary accuracy is particularly useful for this binary classification task.
4. Complexity: The model should balance complexity and interpretability. A deep neural network (DNN) can capture non-linear relationships while still being interpretable with feature importance techniques.

**Selected ML Algorithms**
Given the above criteria, a **Deep Neural Network** (DNN) was selected for the following reasons:
* Ability to handle complex patterns in large datasets.
* Flexibility in learning both numerical and categorical features.
* The architecture can be easily tuned (e.g., number of layers, neurons)

```python

def _build_keras_model(tf_transform_output: TFTransformOutput
                       ) -> tf.keras.Model:
  """Creates a DNN Keras model for classifying taxi data.

  Args:
    tf_transform_output: [TFTransformOutput], the outputs from Transform

  Returns:
    A keras Model.
  """
  feature_spec = tf_transform_output.transformed_feature_spec().copy()
  feature_spec.pop(_LABEL_KEY)

  inputs = {}
  for key, spec in feature_spec.items():
    if isinstance(spec, tf.io.VarLenFeature):
      inputs[key] = tf.keras.layers.Input(
          shape=[None], name=key, dtype=spec.dtype, sparse=True)
    elif isinstance(spec, tf.io.FixedLenFeature):
      inputs[key] = tf.keras.layers.Input(
          shape=spec.shape or [1], name=key, dtype=spec.dtype)
    else:
      raise ValueError('Spec type is not supported: ', key, spec)

  output = tf.keras.layers.Concatenate()(tf.nest.flatten(inputs))
  output = tf.keras.layers.Dense(100, activation='relu')(output)
  output = tf.keras.layers.Dense(70, activation='relu')(output)
  output = tf.keras.layers.Dense(50, activation='relu')(output)
  output = tf.keras.layers.Dense(20, activation='relu')(output)
  output = tf.keras.layers.Dense(1)(output)
  return tf.keras.Model(inputs=inputs, outputs=output)

```
## Machine learning model training and development

**Dataset Sampling and Justification**
The dataset was split into training and evaluation datasets to ensure that the model can generalize to unseen data. A random sampling strategy was used to ensure diversity within each subset, reflecting the distribution of the data.

**Implementation of Model Training**
* Distributed Training: The training process adheres to Google
* Cloud best practices by utilizing TensorFlow's built-in distribution strategies.
* Device Usage and Monitoring: TensorBoard is integrated for monitoring training metrics and model performance.

```python

def run_fn(fn_args: tfx.components.FnArgs):
  """Train the model based on given args.

  Args:
    fn_args: Holds args used to train the model as name/value pairs.
  """
  tf_transform_output = tft.TFTransformOutput(fn_args.transform_output)

  train_dataset = _input_fn(fn_args.train_files, fn_args.data_accessor,
                            tf_transform_output, _BATCH_SIZE)
  eval_dataset = _input_fn(fn_args.eval_files, fn_args.data_accessor,
                           tf_transform_output, _BATCH_SIZE)

  model = _build_keras_model(tf_transform_output)

  model.compile(
      loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
      optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
      metrics=[tf.keras.metrics.BinaryAccuracy()])

  tensorboard_callback = tf.keras.callbacks.TensorBoard(
      log_dir=fn_args.model_run_dir, update_freq='batch')

  model.fit(
      train_dataset,
      steps_per_epoch=fn_args.train_steps,
      validation_data=eval_dataset,
      validation_steps=fn_args.eval_steps,
      callbacks=[tensorboard_callback])

```
## Machine learning model evaluation

### Evaluation Metrics:

The Binary Crossentropy loss function was chosen due to the
binary nature of the classification task, and the BinaryAccuracy
metric is used to measure the model’s performance.

The BinaryAccuracy metric is employed, which measures the
percentage of correct predictions. This metric is chosen as it
directly relates to the business problem of predicting binary
outcomes.

```python

model.compile(
      loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
      optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
      metrics=[tf.keras.metrics.BinaryAccuracy()])

```

```python

eval_config = tfma.EvalConfig(
    model_specs=[
        tfma.ModelSpec(
            signature_name='serving_default',
            label_key=taxi_constants.LABEL_KEY,
            preprocessing_function_names=['transform_features'],
            )
        ],
    metrics_specs=[
        tfma.MetricsSpec(
            metrics=[
                tfma.MetricConfig(class_name='ExampleCount'),
                tfma.MetricConfig(class_name='BinaryAccuracy',
                  threshold=tfma.MetricThreshold(
                      value_threshold=tfma.GenericValueThreshold(
                          lower_bound={'value': 0.5}),
                      # Change threshold will be ignored if there is no
                      # baseline model resolved from MLMD (first run).
                      change_threshold=tfma.GenericChangeThreshold(
                          direction=tfma.MetricDirection.HIGHER_IS_BETTER,
                          absolute={'value': -1e-10})))
            ]
        )
    ],

```