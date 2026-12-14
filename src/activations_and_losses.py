import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow import keras

def swish(x: tf.float32, beta: tf.float32):
    """Swish activation function."""
    beta = tf.convert_to_tensor(beta, dtype=x.dtype)
    return x * tf.nn.sigmoid(beta * x)

class Swish(layers.Layer):
    """Swish activation"""
    def __init__(self, learnable_beta: bool=False, beta_init: tf.float32=1.0, eps: tf.float32=1e-5, **kwargs):
        """Swish layer constructor"""
        super().__init__(**kwargs)
        self.learnable_beta = bool(learnable_beta)
        self.beta_init = float(beta_init)
        self.eps = float(eps)

    def build(self, input_shape):
        """Initializes trainable weights based on tensor's input shape."""
        if self.learnable_beta:
            inv_softplus = float(np.log(np.expm1(self.beta_init))) if self.beta_init > 0 else -20.0
            self.beta_raw = self.add_weight(
                name="beta_raw",
                shape=(),
                initializer=keras.initializers.Constant(inv_softplus),
                trainable=True
            )

        else:
            self.beta_raw = None
            
        super().build(input_shape)

    @property
    def beta(self):
        """Calculates beta Swish parameter."""
        if self.learnable_beta:
            return tf.nn.softplus(self.beta_raw) + self.eps

        else:
            return tf.constant(self.beta_init, dtype=self.compute_dtype)

    def call(self, x):
        """Executes forward Swish pass."""
        beta = tf.cast(self.beta, x.dtype)
        return x * tf.nn.sigmoid(beta * x)

    def get_config(self):
        """Returns Swish hyperparameters."""
        config = super().get_config()
        config.update({
            "learnable_beta": self.learnable_beta,
            "beta_init": self.beta_init,
            "eps": self.eps
        })

        return config

@tf.custom_gradient
def HardSwish(x: tf.float32):
    """Hard swish activation function."""
    y = x * tf.nn.relu6(x + 3.0) / 6.0

    def gradient(dy: tf.float32):
        """Calculates gradients (backward pass)"""
        grad = tf.where(
            x <= -3.0, tf.zeros_like(x),
            tf.where(x >= 3.0, tf.ones_like(x), (x / 3.0) + 0.5)
        )

        return dy * grad

    return y, gradient

@keras.utils.register_keras_serializable(package='custom')
class HardSwishLayer(layers.Layer):
    """Contains methods to call hard swish and to show its hyperparameters."""
    def call(self, x: tf.float32):
        """Executes hard swish forward pass."""
        return HardSwish(x)

    def get_config(self):
        """Returns hard swish hyperparameters."""
        return super().get_config()
    
class ResidualConv(layers.Layer):
    """Defines channel-preserving ResidualConv block."""
    def __init__(
        self,
        units=None,
        kernel_size=3,
        strides=1,
        padding='same',
        activation="swish",
        dropout=0.15,
        learnable_alpha=True,
        alpha_init=1.0,
        eps=1e-5,
        use_bias=True,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.units = units
        self.kernel_size = kernel_size
        self.strides = strides
        self.padding = padding
        self.activation = keras.activations.get(activation) if activation is not None else None
        self.dropout_rate = float(dropout)
        self.learnable_alpha = bool(learnable_alpha)
        self.alpha_init = float(alpha_init)
        self.eps = float(eps)
        self.use_bias = bool(use_bias)

        self._conv = None
        self._bn = None
        self._drop = layers.Dropout(self.dropout_rate)
        self._projection = None
        self.alpha_raw = None

    def build(self, input_shape: tf.float32):
        """Initializes the block's internal layers and weights based on tensor shape."""

        # Storing input and output dimensions to determine if the residual add is possible
        # without additional convolution
        in_dim = int(input_shape[-1])
        out_dim = in_dim if self.units is None else int(self.units)

        # 3x3 convolution on residual branch with out_dim number of filters
        self._conv = layers.Conv2D(
            filters=out_dim,
            kernel_size=self.kernel_size,
            strides=self.strides,
            padding=self.padding,
            use_bias=self.use_bias
        )

        # Batch normalization with epsilon to avoid division by zero
        self._bin = layers.BatchNormalization(epsilon=self.eps)

        # 1x1 convolution maps in_dim to out_dim channels to make residual add possible
        if out_dim != in_dim or self.strides != 1:
            self._projection = layers.Conv2D(
                filters=out_dim,
                kernel_size=1,
                strides=self.strides,
                padding='same',
                use_bias=False
            )

        # Creates residual scale alpha
        if self.learnable_alpha:
            inv_softplus = np.log(np.expm1(self.alpha_init)) if self.alpha_init > 0 else -20.0
            self.alpha_raw = self.add_weight(
                name='alpha_raw',
                shape=(),
                initializer=keras.initializers.Constant(inv_softplus),
                trainable=True
            )

        else:
            self.alpha_raw = None

        # Ensures build function is only run once by Keras
        super().build(input_shape)

    @property
    def alpha(self):
        """Calculates alpha."""

        # Turns alpha_raw trainable number into scale that multiplies convolution branch
        if self.learnable_alpha:
            return tf.nn.softplus(self.alpha_raw) + self.eps    # sofplus keeps alpha positive
        
        # If no learnable alpha, then alpha is set to 1.0
        else:
            return tf.constant(self.alpha_init, dtype=self.compute_dtype)

    def call(self, x: tf.float32, training=None):
        """Runs forward pass."""

        # 3x3 convolution and batch normalization
        y = self._conv(x)

        # Activation function if exists
        if self.activation is not None:
            y = self.activation(y)

        # Batch normalization and Dropout
        y = self._bin(y, training=training)
        y = self._drop(y, training=training)

        # Scaling branch by alpha
        a = tf.cast(self.alpha, y.dtype)
        y = a * y

        # Keeps copy of image before convolutions change it
        skip = self._projection(x) if self._projection is not None else x
        y_shape = tf.shape(y)
        skip_shape = tf.shape(skip)

        # Cropping skip image so it is the same height and width as convolution output
        h_off = (skip_shape[1] - y_shape[1]) // 2
        w_off = (skip_shape[2] - y_shape[2]) // 2
        skip = skip[:, h_off:h_off + y_shape[1], w_off:w_off + y_shape[2], :]

        # Returns residual connection
        return skip + y
        
    def get_config(self):
        """Returns hyperparameters."""
        config = super().get_config()
        config.update(
            dict(
                units=self.units,
                kernel_size=self.kernel_size,
                strides=self.strides,
                padding=self.padding,
                activation=keras.activations.serialize(self.activation)
                if self.activation is not None else None,
                dropout=self.dropout_rate,
                learnable_alpha=self.learnable_alpha,
                alpha_init=self.alpha_init,
                eps=self.eps,
                use_bias=self.use_bias,
            )
        )

        return config

class SqueezeExcite2d(layers.Layer):
    """Squeeze and Excitation block."""
    def __init__(self, ratio=16, activation='swish', **kwargs):
        super().__init__(**kwargs)
        self.ratio = int(ratio)
        self.activation = keras.activations.get(activation) if activation else None
        self._dense1 = None
        self._dense2 = None

    def build(self, input_shape):
        """Determines number of input channels and uses convolutions to turn those channels into a gate."""
        if len(input_shape) != 4:
            raise ValueError("SqueezeExcite2D had wrong input shape inputted.")

        c = int(input_shape[-1])
        mid = max(1, c // self.ratio)

        self._dense1 = layers.Conv2D(mid, kernel_size=1, use_bias=True)
        self._dense2 = layers.Conv2D(c, kernel_size=1, use_bias=True)
        super().build(input_shape)

    def call(self, x: tf.float32):
        """Runs forward pass."""
        s = tf.reduce_mean(x, axis=[1, 2], keepdims=True)
        s = self._dense1(s)

        if self.activation is not None:
            s = self.activation(s)

        s = self._dense2(s)
        g = tf.nn.sigmoid(s)

        return x * g

    def get_config(self):
        """Returns dictionary of hyperparameters."""
        config = super().get_config()
        config.update(
            dict(
                ratio=self.ratio,
                activation=keras.activations.serialize(self.activation)
                if self.activation is not None else None,
            )
        )

        return config

def LabelSmoothingCE(e: tf.float32=0.1, from_logits: bool=True):
    """Return categorical crossentropy with label smoothing."""
    return tf.keras.losses.CategoricalCrossentropy(
        label_smoothing=e,
        from_logits=from_logits
    )

class LabelSmoothingCrossEntropy(keras.losses.Loss):
    def __init__(
            self,
            eps=0.1,
            name='label_smoothing_cross_entropy',
            **kwargs
    ):
        """Defines label smoothing cross-entropy."""
        super().__init__(name=name, **kwargs)
        self.eps = float(eps)

        if (eps < 0 or eps > 0.2):
            raise ValueError('Epsilon out of range.')
        
    def call(self, y_true, y_pred):
        """Calls the loss function"""

        # Casts logits and labels as tensorflow float32
        logits = tf.cast(y_pred, tf.float32)
        y_true = tf.cast(y_true, tf.float32)

        # Calculating number of classes
        num_classes = tf.cast(tf.shape(logits)[-1], tf.float32)

        # Smoothing labels and calculating log-probabilities
        smoothed_labels = y_true * (1.0 - self.eps) + self.eps / num_classes
        log_probs = tf.nn.log_softmax(logits, axis=-1)

        # Returns loss value per image
        return -tf.reduce_sum(smoothed_labels * log_probs, axis=-1)

    def get_config(self):
        """Returns hyperparameters."""
        config = super().get_config()
        config.update({
            "eps": self.eps
        })

        return config

def ensure_one_hot(y_true, num_classes, ignore_index=None):
    """Makes labels one-hot matrix"""

    # Converting labels to a tensor for dtype and shape checks
    y_true = tf.convert_to_tensor(y_true)
    
    if y_true.dtype.is_floating and y_true.shape.rank is not None and y_true.shape[-1] is not None:
        row_mask = tf.ones_like(y_true[..., :1], dtype=tf.float32)
        return tf.cast(y_true, tf.float32), row_mask

    # Flattens IDs to one value per example
    y_int = tf.cast(tf.reshape(y_true, [-1]), tf.int32)

    # Determines which images stay in loss or are dropped 
    if ignore_index is None:
        keep = tf.ones_like(y_int, dtype=tf.bool)  # Every image is kept in loss
    else:
        keep = tf.not_equal(y_int, tf.cast(ignore_index, tf.int32))  # Images are kept if label != ignore_index

    # Keeps class IDs where keep is true, writes 0 where keep is false
    safe_y = tf.where(keep, y_int, tf.zeros_like(y_int))
    y_one_hot = tf.one_hot(safe_y, depth=tf.cast(num_classes, tf.int32), dtype=tf.float32)
    row_mask = tf.cast(tf.reshape(keep, [-1, 1]), tf.float32)

    return y_one_hot * row_mask, row_mask

class FocalLossMultiClass(keras.losses.Loss):
    def __init__(
        self,
        gamma=2.0,
        alpha=0.25,
        from_logits=True,
        ignore_index=None,
        reduction=keras.losses.Reduction.SUM_OVER_BATCH_SIZE,
        name='focal_loss_multiclass'
    ):
        """Defines multi-class focal loss."""
        super().__init__(reduction=reduction, name=name)
        self.alpha = None if alpha is None else tf.convert_to_tensor(alpha)
        self.gamma = float(gamma)
        self.ignore_index = ignore_index

    def call(self, y_true, y_pred):
        """Computes the focal loss for one batch."""

        # Casting predictions as flaot32 for math
        logits = tf.cast(y_pred, tf.float32)

        # Gets number of classes using known static size if available or tensor shape otherwise
        num_classes = (
            logits.shape[-1]
            if logits.shape[-1] is not None
            else tf.shape(logits)[-1]
        )

        # Producing one-hot label matrix and mask of which rows count
        y_one_hot, row_mask = ensure_one_hot(y_true, num_classes=num_classes, ignore_index=self.ignore_index)
        y_one_hot = tf.cast(y_one_hot, logits.dtype)

        # Calculating categorical crossentropy (confident correct gives small ce
        # and confident wrong gives large ce)
        log_probs = tf.nn.log_softmax(logits, axis=-1)

        log_pt = tf.reduce_sum(
            y_one_hot * log_probs,
            axis=-1
        )

        ce = -log_pt

        # Calculating predicted probability of true class
        pt = tf.exp(log_pt)
        focal_factor = tf.pow(
            tf.maximum(1.0 - pt, 0.0),
            self.gamma
        )

        # Applying optional class weight, then calculating per-image loss
        if self.alpha is not None:
            alpha = tf.cast(self.alpha, logits.dtype)

            if alpha.shape.rank == 0:
                alpha_t = alpha

            else:
                alpha_t = tf.reduce_sum(
                    y_one_hot * alpha,
                    axis=-1
                )

            loss = alpha_t * focal_factor * ce

        else:
            loss = focal_factor * ce

        # Applying mask
        row_mask = tf.cast(
            tf.squeeze(row_mask, axis=-1),
            loss.dtype
        )

        return loss * row_mask

class MacroF1Meter(tf.keras.metrics.Metric):    
    def __init__(self, num_classes: tf.int32=10, name='macro_f1', **kw):
        super().__init__(name=name, **kw)
        self.num_classes = num_classes

        # Safe error handling if no number of classes
        if num_classes is None:
            raise ValueError("num_classes must be entered.")

        # Calculates running total of true positives, false positives, and false negatives
        self.tp = self.add_weight(name='tp', shape=(num_classes,), initializer='zeros', dtype=tf.float32)
        self.fp = self.add_weight(name='fp', shape=(num_classes,), initializer='zeros', dtype=tf.float32)
        self.fn = self.add_weight(name='fn', shape=(num_classes,), initializer='zeros', dtype=tf.float32)  
    
    def update_state(self, y_true, y_pred, sample_weight=None):
        """Adds one batch of images to the running tp, fp, fn."""

        # Reads true class
        if y_true.shape.rank == y_pred.shape.rank:
            y_true = tf.argmax(y_true, axis=-1)

        y_true = tf.cast(y_true, tf.int32)

        # Reads predicted class
        probs = tf.nn.softmax(
            tf.cast(y_pred, tf.float32),
            axis=-1
        )
        
        y_pred = tf.argmax(probs, axis=-1, output_type=tf.int32)

        y_true = tf.reshape(y_true, [-1])
        y_pred = tf.reshape(y_pred, [-1])

        # Weighting each image
        if sample_weight is None:
            weights = tf.ones_like(y_true, dtype=tf.float32)

        else:
            weights = tf.cast(sample_weight, tf.float32)
            weights = tf.broadcast_to(weights, tf.shape(y_true))
            weights = tf.reshape(weights, [-1])

        # Adding tp, fp, and fn counts
        tp = tf.math.confusion_matrix(
            y_true,
            y_pred,
            num_classes=self.num_classes,
            weights=weights,
            dtype=tf.float32
        )

        self.tp.assign_add(tf.linalg.diag_part(tp))
        self.fp.assign_add(tf.reduce_sum(tp, axis=0) - tf.linalg.diag_part(tp))
        self.fn.assign_add(tf.reduce_sum(tp, axis=1) - tf.linalg.diag_part(tp))

    def result(self):
        """Calculates Macro-F1."""
        precision = self.tp / (self.tp + self.fp + 1e-7)
        recall = self.tp / (self.tp + self.fn + 1e-7)

        f1 = (2.0 * precision * recall / (precision + recall + 1e-7))

        return tf.reduce_mean(f1)

    def reset_states(self):
        """Clears tp, fp, and fn counts."""
        self.tp.assign(tf.zeros_like(self.tp))
        self.fp.assign(tf.zeros_like(self.fp))
        self.fn.assign(tf.zeros_like(self.fn))

    def reset_state(self):
        """Resets states."""
        self.reset_states()