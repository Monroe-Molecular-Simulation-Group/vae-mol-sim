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
from tensorflow_probability.python.bijectors.rational_quadratic_spline import (
    tensor_util,
    dtype_util,
    assert_util,
    functools,
    _ensure_at_least_1d,
    _knot_positions,
    _SplineShared,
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
        self._periodic_dofs = periodic_dofs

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

        if self._periodic_dofs is not None:
            self._periodic_dofs = np.array(self._periodic_dofs)
            if self._periodic_dofs.shape[0] != self._event_shape[-1]:
                raise ValueError('Specification of periodic degrees of freedom must match event shape. '
                                 'event_shape: `{!r}`, periodic_dofs shape: `{!r}`'.format(
                                     self._event_shape[-1], self._periodic_dofs.shape))
            self._has_periodic = np.any(self._periodic_dofs)
        else:
            self._has_periodic = False
            self._periodic_dofs = np.array([False] * self._event_shape[-1])

        self._periodic_event_size = self._event_size + int(np.sum(self._periodic_dofs))
        self._periodic_mask = np.column_stack([np.ones_like(self._periodic_dofs), self._periodic_dofs])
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
                x = tf.boolean_mask(sel_combine, self._periodic_mask, axis=(tensorshape_util.rank(x.shape) - 1))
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


class PeriodicRationalQuadraticSpline(tfp.bijectors.RationalQuadraticSpline):
    """
    Modifies tfp RationalQuadraticSpline so that if have periodic degrees of freedom, slope
    at boundaries is learned (instead of fixed at 1).
    """

    def __init__(self,
                 bin_widths,
                 bin_heights,
                 knot_slopes,
                 periodic_dofs,
                 range_min=-1,
                 validate_args=False,
                 name=None):
        """Construct a new PeriodicRationalQuadraticSpline bijector.

        For each argument, the innermost axis indexes bins/knots and batch axes
        index axes of `x`/`y` spaces. A `RationalQuadraticSpline` with a separate
        transform for each of three dimensions might have `bin_widths` shaped
        `[3, 32]`. To use the same spline for each of `x`'s three dimensions we may
        broadcast against `x` and use a `bin_widths` parameter shaped `[32]`.
        Parameters will be broadcast against each other and against the input
        `x`/`y`s, so if we want fixed slopes, we can use kwarg `knot_slopes=1`.

        A typical recipe for acquiring compatible bin widths and heights would be:

        ```python
        nbins = unconstrained_vector.shape[-1]
        range_min, range_max, min_bin_size = -1, 1, 1e-2
        scale = range_max - range_min - nbins * min_bin_size
        bin_widths = tf.math.softmax(unconstrained_vector) * scale + min_bin_size
        ```

        Args:
          bin_widths: The widths of the spans between subsequent knot `x` positions,
            a floating point `Tensor`. Must be positive, and at least 1-D. Innermost
            axis must sum to the same value as `bin_heights`. The knot `x` positions
            will be a first at `range_min`, followed by knots at `range_min +
            cumsum(bin_widths, axis=-1)`.
          bin_heights: The heights of the spans between subsequent knot `y`
            positions, a floating point `Tensor`. Must be positive, and at least
            1-D. Innermost axis must sum to the same value as `bin_widths`. The knot
            `y` positions will be a first at `range_min`, followed by knots at
            `range_min + cumsum(bin_heights, axis=-1)`.
          knot_slopes: The slope of the spline at each knot, a floating point
            `Tensor`. Must be positive. Behavior depends on periodic_dofs. Where
            False, `1`s are used for the first and last knots corresponding to
            `range_min` and `range_min + sum(bin_widths, axis=-1)`. Where have
            periodic DOFs, instead takes slope at `range_min` knot and uses that
            for `range_max` knot.
          periodic_dofs: A boolean list or array indicating where have periodic DOFs.
          range_min: The `x`/`y` position of the first knot, which has implicit
            slope `1`. `range_max` is implicit, and can be computed as `range_min +
            sum(bin_widths, axis=-1)`. Scalar floating point `Tensor`.
          validate_args: Toggles argument validation (can hurt performance).
          name: Optional name scope for associated ops. (Defaults to
            `'RationalQuadraticSpline'`).
        """
        parameters = dict(locals())
        with tf.name_scope(name or 'RationalQuadraticSpline') as name:
            dtype = dtype_util.common_dtype([bin_widths, bin_heights, knot_slopes, range_min], dtype_hint=tf.float32)
            self._bin_widths = tensor_util.convert_nonref_to_tensor(bin_widths, dtype=dtype, name='bin_widths')
            self._bin_heights = tensor_util.convert_nonref_to_tensor(bin_heights, dtype=dtype, name='bin_heights')
            self._knot_slopes = tensor_util.convert_nonref_to_tensor(knot_slopes, dtype=dtype, name='knot_slopes')
            self._range_min = tensor_util.convert_nonref_to_tensor(range_min, dtype=dtype, name='range_min')
            super(tfp.bijectors.RationalQuadraticSpline, self).__init__(dtype=dtype,
                                                                        forward_min_event_ndims=0,
                                                                        validate_args=validate_args,
                                                                        parameters=parameters,
                                                                        name=name)
            self._periodic_dofs = tensor_util.convert_nonref_to_tensor(periodic_dofs, dtype=bool, name='periodic_dofs')

    def _compute_shared(self, x=None, y=None):
        """Captures shared computations across forward/inverse/logdet.

        Only one of `x` or `y` should be specified.

        Args:
          x: The `x` values we will search for.
          y: The `y` values we will search for.

        Returns:
          data: A namedtuple with named fields containing shared computations.
        """
        assert (x is None) != (y is None)
        is_x = x is not None

        range_min = tf.convert_to_tensor(self.range_min, name='range_min')
        kx = _knot_positions(self.bin_widths, range_min)
        ky = _knot_positions(self.bin_heights, range_min)
        kd = _ensure_at_least_1d(self.knot_slopes)
        # Take first set of slopes and make last set same
        kd = tf.concat([kd, kd[..., :1]], axis=-1)
        shape_kd = tf.shape(kd)
        # Create a mask where True, takes kd, and false inserts 1's
        # That way only non-periodic slopes become ones for min and max knots
        kd_base_mask = tf.ones((shape_kd[-2], shape_kd[-1] - 2), dtype=bool)
        kd_mask = tf.concat(
            [
                tf.expand_dims(self._periodic_dofs, 1),
                kd_base_mask,
                tf.expand_dims(self._periodic_dofs, 1),
            ],
            axis=1,
        )
        kd = tf.where(kd_mask, kd, tf.ones_like(kd))

        kx_or_ky = kx if is_x else ky
        kx_or_ky_min = kx_or_ky[..., 0]
        kx_or_ky_max = kx_or_ky[..., -1]
        x_or_y = x if is_x else y
        out_of_bounds = (x_or_y <= kx_or_ky_min) | (x_or_y >= kx_or_ky_max)
        x_or_y = tf.where(out_of_bounds, kx_or_ky_min, x_or_y)

        shape = functools.reduce(
            tf.broadcast_dynamic_shape,
            (
                tf.shape(x_or_y[..., tf.newaxis]),  # Add a n_knots dim.
                tf.shape(kx),
                tf.shape(ky),
                tf.shape(kd)))

        bc_x_or_y = tf.broadcast_to(x_or_y, shape[:-1])
        bc_kx = tf.broadcast_to(kx, shape)
        bc_ky = tf.broadcast_to(ky, shape)
        bc_kd = tf.broadcast_to(kd, shape)
        bc_kx_or_ky = bc_kx if is_x else bc_ky
        indices = tf.maximum(
            tf.zeros([], dtype=tf.int64),
            tf.searchsorted(bc_kx_or_ky[..., :-1], bc_x_or_y[..., tf.newaxis], side='right', out_type=tf.int64) - 1)

        def gather_squeeze(params, indices):
            rank = tensorshape_util.rank(indices.shape)
            if rank is None:
                raise ValueError('`indices` must have statically known rank.')
            return tf.gather(params, indices, axis=-1, batch_dims=rank - 1)[..., 0]

        x_k = gather_squeeze(bc_kx, indices)
        x_kp1 = gather_squeeze(bc_kx, indices + 1)
        y_k = gather_squeeze(bc_ky, indices)
        y_kp1 = gather_squeeze(bc_ky, indices + 1)
        d_k = gather_squeeze(bc_kd, indices)
        d_kp1 = gather_squeeze(bc_kd, indices + 1)
        h_k = y_kp1 - y_k
        w_k = x_kp1 - x_k
        s_k = h_k / w_k

        return _SplineShared(out_of_bounds=out_of_bounds,
                             x_k=x_k,
                             y_k=y_k,
                             d_k=d_k,
                             d_kp1=d_kp1,
                             h_k=h_k,
                             w_k=w_k,
                             s_k=s_k)

    def _parameter_control_dependencies(self, is_init):
        """Validate parameters."""
        bw, bh, kd = None, None, None
        try:
            shape = tf.broadcast_static_shape(self.bin_widths.shape, self.bin_heights.shape)
        except ValueError as e:
            raise ValueError('`bin_widths`, `bin_heights` must broadcast: {}'.format(str(e)))
        bin_sizes_shape = shape
        try:
            shape = tf.broadcast_static_shape(shape[:-1], self.knot_slopes.shape[:-1])
        except ValueError as e:
            raise ValueError('`bin_widths`, `bin_heights`, and `knot_slopes` must broadcast on '
                             'batch axes: {}'.format(str(e)))

        assertions = []
        if (tensorshape_util.is_fully_defined(bin_sizes_shape[-1:])
                and tensorshape_util.is_fully_defined(self.knot_slopes.shape[-1:])):
            if tensorshape_util.rank(self.knot_slopes.shape) > 0:
                num_interior_knots = tensorshape_util.dims(bin_sizes_shape)[-1]
                if tensorshape_util.dims(self.knot_slopes.shape)[-1] not in (1, num_interior_knots):
                    raise ValueError('Innermost axis of non-scalar `knot_slopes` must broadcast with '
                                     '{}; got {}.'.format(num_interior_knots, self.knot_slopes.shape))
        elif self.validate_args:
            if is_init != any(tensor_util.is_ref(t) for t in (self.bin_widths, self.bin_heights, self.knot_slopes)):
                bw = tf.convert_to_tensor(self.bin_widths) if bw is None else bw
                bh = tf.convert_to_tensor(self.bin_heights) if bh is None else bh
                kd = _ensure_at_least_1d(self.knot_slopes) if kd is None else kd
                shape = tf.broadcast_dynamic_shape(tf.shape((bw + bh)), tf.shape(kd))
                assertions.append(
                    assert_util.assert_greater(tf.shape(shape)[0],
                                               tf.zeros([], dtype=shape.dtype),
                                               message='`(bin_widths + bin_heights)` must broadcast '
                                               'with `knot_slopes` to at least 1-D.'))

        if not self.validate_args:
            assert not assertions
            return assertions

        if (is_init != tensor_util.is_ref(self.bin_widths) or is_init != tensor_util.is_ref(self.bin_heights)):
            bw = tf.convert_to_tensor(self.bin_widths) if bw is None else bw
            bh = tf.convert_to_tensor(self.bin_heights) if bh is None else bh
            assertions += [
                assert_util.assert_near(tf.reduce_sum(bw, axis=-1),
                                        tf.reduce_sum(bh, axis=-1),
                                        message='`sum(bin_widths, axis=-1)` must equal '
                                        '`sum(bin_heights, axis=-1)`.'),
            ]
        if is_init != tensor_util.is_ref(self.bin_widths):
            bw = tf.convert_to_tensor(self.bin_widths) if bw is None else bw
            assertions += [
                assert_util.assert_positive(bw, message='`bin_widths` must be positive.'),
            ]
        if is_init != tensor_util.is_ref(self.bin_heights):
            bh = tf.convert_to_tensor(self.bin_heights) if bh is None else bh
            assertions += [
                assert_util.assert_positive(bh, message='`bin_heights` must be positive.'),
            ]
        if is_init != tensor_util.is_ref(self.knot_slopes):
            kd = _ensure_at_least_1d(self.knot_slopes) if kd is None else kd
            assertions += [
                assert_util.assert_positive(kd, message='`knot_slopes` must be positive.'),
            ]
        return assertions
