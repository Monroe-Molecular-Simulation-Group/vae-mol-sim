"""
Tests of periodic autoregressive networks.
"""

import numpy as np

import tensorflow as tf
import tensorflow_probability as tfp

from vaemolsim.periodic_autoregressive_network import PeriodicAutoregressiveNetwork


class TestPeriodicAutoregressiveNetwork:

    compare_attrs = [
        '_params',
        '_event_shape',
        '_conditional',
        '_conditional_event_shape',
        '_hidden_units',
        '_input_order_param',
        '_hidden_degrees',
        '_event_size',
        '_event_ndims',
        '_input_order',
    ]

    def input_data(self, dims):
        return tf.random.normal(dims)

    def autonet_class(self, dim, **kwargs):
        return PeriodicAutoregressiveNetwork(dim, **kwargs)

    def test_default_1d(self):
        anet = self.autonet_class(2, event_shape=1)
        out = anet(self.input_data([10, 1]))
        compare_net = tfp.bijectors.AutoregressiveNetwork(2, event_shape=1)
        compare_out = compare_net(self.input_data([10, 1]))
        assert out.shape == compare_out.shape
        for attr in self.compare_attrs:
            assert np.all(getattr(anet, attr) == getattr(compare_net, attr))
        for i in range(len(compare_net._masks)):
            assert np.all(anet._masks[i] == compare_net._masks[i])

    def test_default(self):
        anet = self.autonet_class(2, event_shape=3)
        out = anet(self.input_data([10, 3]))
        compare_net = tfp.bijectors.AutoregressiveNetwork(2, event_shape=3)
        compare_out = compare_net(self.input_data([10, 3]))
        assert out.shape == compare_out.shape
        for attr in self.compare_attrs:
            assert np.all(getattr(anet, attr) == getattr(compare_net, attr))
        for i in range(len(compare_net._masks)):
            assert np.all(anet._masks[i] == compare_net._masks[i])

    def test_hidden_dims(self):
        anet = self.autonet_class(2, event_shape=3, hidden_units=[
            9,
        ])
        out = anet(self.input_data([10, 3]))
        compare_net = tfp.bijectors.AutoregressiveNetwork(2, event_shape=3, hidden_units=[
            9,
        ])
        compare_out = compare_net(self.input_data([10, 3]))
        assert out.shape == compare_out.shape
        for attr in self.compare_attrs:
            assert np.all(getattr(anet, attr) == getattr(compare_net, attr))
        for i in range(len(compare_net._masks)):
            assert np.all(anet._masks[i] == compare_net._masks[i])

    def test_hidden_conditional(self):
        anet = self.autonet_class(2, event_shape=3, hidden_units=[
            9,
        ], conditional=True, conditional_event_shape=2)
        out = anet(self.input_data([10, 3]), conditional_input=self.input_data([10, 2]))
        compare_net = tfp.bijectors.AutoregressiveNetwork(2,
                                                          event_shape=3,
                                                          hidden_units=[
                                                              9,
                                                          ],
                                                          conditional=True,
                                                          conditional_event_shape=2)
        compare_out = compare_net(self.input_data([10, 3]), conditional_input=self.input_data([10, 2]))
        assert out.shape == compare_out.shape
        for attr in self.compare_attrs:
            assert np.all(getattr(anet, attr) == getattr(compare_net, attr))
        for i in range(len(compare_net._masks)):
            assert np.all(anet._masks[i] == compare_net._masks[i])
        assert anet._conditional_size == compare_net._conditional_size
        assert anet._conditional_ndims == compare_net._conditional_ndims

    def test_periodic_1d(self):
        anet = self.autonet_class(2, event_shape=1, periodic_dofs=[
            True,
        ])
        assert anet._has_periodic
        assert np.all(anet._periodic_dofs == np.array([
            True,
        ]))
        assert anet._periodic_event_size == 2
        out = anet(self.input_data([10, 1]))
        assert out.shape == (10, 1, 2)
        assert anet._masks[0].shape == (2, 2)

    def test_periodic_default(self):
        anet = self.autonet_class(2, event_shape=3, periodic_dofs=[False, False, True])
        assert anet._has_periodic
        assert np.all(anet._periodic_dofs == np.array([False, False, True]))
        assert anet._periodic_event_size == 4
        out = anet(self.input_data([10, 3]))
        assert out.shape == (10, 3, 2)
        assert anet._masks[0].shape == (4, 6)

    def test_periodic_hidden_dims(self):
        anet = self.autonet_class(2, event_shape=3, hidden_units=[
            9,
        ], periodic_dofs=[False, False, True])
        assert anet._has_periodic
        assert np.all(anet._periodic_dofs == np.array([False, False, True]))
        assert anet._periodic_event_size == 4
        out = anet(self.input_data([10, 3]))
        assert out.shape == (10, 3, 2)
        assert anet._masks[0].shape == (4, 9)
        assert anet._masks[-1].shape == (9, 6)

    def test_periodic_hidden_conditional(self):
        anet = self.autonet_class(2,
                                  event_shape=3,
                                  hidden_units=[
                                      9,
                                  ],
                                  conditional=True,
                                  conditional_event_shape=2,
                                  periodic_dofs=[False, False, True])
        assert anet._has_periodic
        assert np.all(anet._periodic_dofs == np.array([False, False, True]))
        assert anet._periodic_event_size == 4
        out = anet(self.input_data([10, 3]), conditional_input=self.input_data([10, 2]))
        assert out.shape == (10, 3, 2)
        assert anet._masks[0].shape == (4, 9)
        assert anet._masks[-1].shape == (9, 6)
        assert anet._conditional
