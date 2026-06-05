import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp

from tensorflow_probability.python.bijectors.masked_autoregressive import (
    _create_input_order,
    _create_degrees,
    _make_masked_initializer,
    _make_masked_constraint,
    ps,
    tensorshape_util,
)


class PeriodicAutoregressiveNetwork(tfp.bijectors.AutoregressiveNetwork):
    """
  Version of tensorflow-probability AutoregressiveNetwork that handles
  periodic degrees of freedom. Only includes one additional input, which
  is a boolean array-like indicating which degrees of freedom are
  pariodic. If use this with periodic_dofs specified, MUST ensure that
  flow is over interval [-pi, pi] so that application of sine and cosine
  transforms applied before application of network are appropriate.
  """

    def __init__(self, params, periodic_dofs=None, **kwargs):
        super().__init__(params, **kwargs)

        if periodic_dofs is not None:
            periodic_dofs = np.array(periodic_dofs)
            if periodic_dofs.shape[0] != self._event_shape[0]:
                raise ValueError('Specification of periodic degrees of freedom must match event shape. '
                                 'event_shape: `{!r}`, periodic_dofs shape: `{!r}`'.format(
                                     self._event_shape[0], periodic_dofs.shape))
            self._has_periodic = np.any(periodic_dofs)
            self._periodic_dofs = periodic_dofs
        else:
            self._has_periodic = False
            self._periodic_dofs = np.array([False] * self._event_shape[0])
        self._periodic_event_size = self._event_size + int(np.sum(self._periodic_dofs))
        self._periodic_mask = np.column_stack([np.ones_like(self._periodic_dofs), self._periodic_dofs])

    def build(self, input_shape):
        """See tfkl.Layer.build."""
        if self._event_shape is None:
            # `event_shape` wasn't specied at __init__, so infer from `input_shape`.
            self._event_shape = [tf.compat.dimension_value(input_shape[-1])]
            self._event_size = self._event_shape[-1]
            self._event_ndims = len(self._event_shape)
            # Should we throw if input_shape has rank > 2?

        if input_shape[-1] != self._event_shape[-1]:
            raise ValueError('Invalid final dimension of `input_shape`. '
                             'Expected `{!r}`, but got `{!r}`'.format(self._event_shape[-1], input_shape[-1]))

        # Construct the masks.
        self._input_order = _create_input_order(
            self._event_size,
            self._input_order_param,
        )
        self._masks = _make_periodic_dense_autoregressive_masks(
            params=self._params,
            event_size=self._event_size,
            hidden_units=self._hidden_units,
            input_order=self._input_order,
            hidden_degrees=self._hidden_degrees,
            periodic_dofs=self._periodic_dofs,
        )

        outputs = [tf.keras.Input((self._periodic_event_size, ), dtype=self.dtype)]
        inputs = outputs[0]
        if self._conditional:
            conditional_input = tf.keras.Input((self._conditional_size, ), dtype=self.dtype)
            inputs = [inputs, conditional_input]

        # Input-to-hidden, hidden-to-hidden, and hidden-to-output layers:
        #  [..., self._periodic_event_size] -> [..., self._hidden_units[0]].
        #  [..., self._hidden_units[k-1]] -> [..., self._hidden_units[k]].
        #  [..., self._hidden_units[-1]] -> [..., self._event_size * self._params].
        layer_output_sizes = self._hidden_units + [self._event_size * self._params]
        for k in range(len(self._masks)):
            autoregressive_output = tf.keras.layers.Dense(
                layer_output_sizes[k],
                activation=None,
                use_bias=self._use_bias,
                kernel_initializer=_make_masked_initializer(self._masks[k], self._kernel_initializer),
                bias_initializer=self._bias_initializer,
                kernel_regularizer=self._kernel_regularizer,
                bias_regularizer=self._bias_regularizer,
                kernel_constraint=_make_masked_constraint(self._masks[k], self._kernel_constraint),
                bias_constraint=self._bias_constraint,
                dtype=self.dtype)(outputs[-1])
            if (self._conditional and ((self._conditional_layers == 'all_layers') or
                                       ((self._conditional_layers == 'first_layer') and (k == 0)))):
                conditional_output = tf.keras.layers.Dense(layer_output_sizes[k],
                                                           activation=None,
                                                           use_bias=False,
                                                           kernel_initializer=self._kernel_initializer,
                                                           bias_initializer=None,
                                                           kernel_regularizer=self._kernel_regularizer,
                                                           bias_regularizer=None,
                                                           kernel_constraint=self._kernel_constraint,
                                                           bias_constraint=None,
                                                           dtype=self.dtype)(conditional_input)
                outputs.append(tf.keras.layers.Add()([autoregressive_output, conditional_output]))
            else:
                outputs.append(autoregressive_output)
            if k + 1 < len(self._masks):
                outputs.append(tf.keras.layers.Activation(self._activation)(outputs[-1]))
        self._network = tf.keras.models.Model(inputs=inputs, outputs=outputs[-1])
        # Allow network to be called with inputs of shapes that don't match
        # the specs of the network's input layers.
        self._network.input_spec = None
        # Record that the layer has been built.
        super(tfp.bijectors.AutoregressiveNetwork, self).build(input_shape)

    def call(self, x, conditional_input=None):
        """Transforms the inputs and returns the outputs.

    Suppose `x` has shape `batch_shape + event_shape` and `conditional_input`
    has shape `conditional_batch_shape + conditional_event_shape`. Then, the
    output shape is:
    `broadcast(batch_shape, conditional_batch_shape) + event_shape + [params]`.

    Also see `tfkl.Layer.call` for some generic discussion about Layer calling.

    Args:
      x: A `Tensor`. Primary input to the layer.
      conditional_input: A `Tensor. Conditional input to the layer. This is
        required iff the layer is conditional.

    Returns:
      y: A `Tensor`. The output of the layer. Note that the leading dimensions
         follow broadcasting rules described above.
    """
        with tf.name_scope(self.name or 'AutoregressiveNetwork_call'):
            x = tf.convert_to_tensor(x, dtype=self.dtype, name='x')
            # TODO(b/67594795): Better support for dynamic shapes.
            input_shape = ps.shape(x)
            if tensorshape_util.rank(x.shape) == 1:
                x = x[tf.newaxis, ...]
            if self._has_periodic:
                # Compute sines and cosines
                sin_x = tf.math.sin(x)
                cos_x = tf.math.cos(x)
                # Insert into input where have periodic degrees of freedom
                sel_sin = tf.where(self._periodic_dofs, sin_x, x)
                sel_cos = tf.where(self._periodic_dofs, cos_x, tf.zeros_like(cos_x))
                sel_combine = tf.stack([sel_sin, sel_cos], axis=-1)
                x = tf.boolean_mask(sel_combine, self._periodic_mask, axis=1)
            if self._conditional:
                if conditional_input is None:
                    raise ValueError('`conditional_input` must be passed as a named '
                                     'argument')
                conditional_input = tf.convert_to_tensor(conditional_input, dtype=self.dtype, name='conditional_input')
                conditional_batch_shape = ps.shape(conditional_input)[:-1]
                if tensorshape_util.rank(conditional_input.shape) == 1:
                    conditional_input = conditional_input[tf.newaxis, ...]
                x = [x, conditional_input]
                output_shape = ps.concat(
                    [ps.broadcast_shape(conditional_batch_shape, input_shape[:-1]), input_shape[-1:]], axis=0)
            else:
                output_shape = input_shape
            return tf.reshape(self._network(x), tf.concat([output_shape, [self._params]], axis=0))


def _make_periodic_dense_autoregressive_masks(
    params,
    event_size,
    hidden_units,
    input_order='left-to-right',
    hidden_degrees='equal',
    periodic_dofs=None,
    seed=None,
):
    """Creates masks for use in dense MADE [Germain et al. (2015)][1] networks.

  See the documentation for `AutoregressiveNetwork` for the theory and
  application of MADE networks. This function lets you construct your own dense
  MADE networks by applying the returned masks to each dense layer. E.g. a
  consider an autoregressive network that takes `event_size`-dimensional vectors
  and produces `params`-parameters per input, with `num_hidden` hidden layers,
  with `hidden_size` hidden units each.

  ```python
  def random_made(x):
    masks = tfb._make_dense_autoregressive_masks(
        params=params,
        event_size=event_size,
        hidden_units=[hidden_size] * num_hidden)
    output_sizes = [hidden_size] * num_hidden
    input_size = event_size
    for (mask, output_size) in zip(masks, output_sizes):
      mask = tf.cast(mask, tf.float32)
      x = tf.matmul(x, tf.random.normal([input_size, output_size]) * mask)
      x = tf.nn.relu(x)
      input_size = output_size
    x = tf.matmul(
        x,
        tf.random.normal([input_size, params * event_size]) * masks[-1])
    x = tf.reshape(x, [-1, event_size, params])
    return x

  y = random_made(tf.zeros([1, event_size]))
  assert [1, event_size, params] == y.shape
  ```

  Each mask is a Numpy boolean array. All masks have the shape `[input_size,
  output_size]`. For example, if we `hidden_units` is a list of two integers,
  the mask shapes will be: `[event_size, hidden_units[0]], [hidden_units[0],
  hidden_units[1]], [hidden_units[1], params * event_size]`.

  You can extend this example with trainable parameters and constraints if
  necessary.

  Args:
    params: Python integer specifying the number of parameters to output
      per input.
    event_size: Python integer specifying the shape of the input to this layer.
    hidden_units: Python `list`-like of non-negative integers, specifying
      the number of units in each hidden layer.
    input_order: Order of degrees to the input units: 'random', 'left-to-right',
      'right-to-left', or an array of an explicit order. For example,
      'left-to-right' builds an autoregressive model
      p(x) = p(x1) p(x2 | x1) ... p(xD | x<D).
    hidden_degrees: Method for assigning degrees to the hidden units:
      'equal', 'random'. If 'equal', hidden units in each layer are allocated
      equally (up to a remainder term) to each degree. Default: 'equal'.
    periodic_dofs: `list`-like of booleans indicating which degreees of
      freedom in event_size are periodic
    seed: If not `None`, seed to use for 'random' `input_order` and
      `hidden_degrees`.

  Returns:
    masks: A list of masks that should be applied the dense matrices of
      individual densely connected layers in the MADE network. Each mask is a
      Numpy boolean array.

  #### References

  [1]: Mathieu Germain, Karol Gregor, Iain Murray, and Hugo Larochelle. MADE:
       Masked Autoencoder for Distribution Estimation. In _International
       Conference on Machine Learning_, 2015. https://arxiv.org/abs/1502.03509
  """
    if seed is None:
        input_order_seed = None
        degrees_seed = None
    else:
        input_order_seed, degrees_seed = np.random.RandomState(seed).randint(2**31, size=2)
    input_order = _create_input_order(event_size, input_order, seed=input_order_seed)
    masks = _create_periodic_masks(
        _create_degrees(input_size=event_size,
                        hidden_units=hidden_units,
                        input_order=input_order,
                        hidden_degrees=hidden_degrees,
                        seed=degrees_seed),
        periodic_dofs=periodic_dofs,
    )
    # In the final layer, we will produce `params` outputs for each of the
    # `event_size` inputs.  But `masks[-1]` has shape `[hidden_units[-1],
    # event_size]`.  Thus, we need to expand the mask to `[hidden_units[-1],
    # event_size * params]` such that all units for the same input are masked
    # identically.  In particular, we tile the mask so the j-th element of
    # `tf.unstack(output, axis=-1)` is a tensor of the j-th parameter/unit for
    # each input.
    #
    # NOTE: Other orderings of the output could be faster -- should benchmark.
    masks[-1] = np.reshape(np.tile(masks[-1][..., tf.newaxis], [1, 1, params]),
                           [masks[-1].shape[0], event_size * params])
    return masks


def _create_periodic_masks(degrees, periodic_dofs=None):
    """Returns a list of binary mask matrices enforcing autoregressivity."""
    # Save original input
    orig_input = degrees[0]
    if periodic_dofs is not None:
        # Change degrees in input to indicate sine-cosine pairs where have periodic dofs
        periodic_mask = np.column_stack([np.ones_like(periodic_dofs), periodic_dofs])
        new_input_order = np.column_stack([degrees[0], degrees[0]])[periodic_mask]
        degrees[0] = new_input_order
    return [
        # Create input->hidden adn hidden->hidden masks.
        inp[:, np.newaxis] <= out for inp, out in zip(degrees[:-1], degrees[1:])
    ] + [
        # Create hidden->output mask.
        degrees[-1][:, np.newaxis] < orig_input
    ]
