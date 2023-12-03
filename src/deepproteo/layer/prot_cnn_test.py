"""Test ProtCNN model."""
import tensorflow as tf

from .prot_cnn import ProtCNN


def test_prot_cnn_is_instantiated_correctly():
    """Test that ProtCNN is instantiated correctly."""
    # Arrange # Act

    pcnn = ProtCNN(conv_out_channels=32, num_classes=2, res_kernel_size=3, max_pool_size=3)

    # Assert
    assert pcnn.name == "ProtCNN"
    assert pcnn.conv_1.name == "ProtCNN_conv_1"
    assert pcnn.residual_block_1.name == "ProtCNN_residual_block_1"
    assert pcnn.residual_block_2.name == "ProtCNN_residual_block_2"
    assert pcnn.max_pool.name == "ProtCNN_max_pool"
    assert pcnn.flatten.name == "ProtCNN_flatten"
    assert pcnn.linear.name == "ProtCNN_output"
    assert pcnn.conv_1.filters == 32
    assert pcnn.conv_1.kernel_size == (1,)
    assert pcnn.conv_1.use_bias is False
    assert pcnn.residual_block_1.out_channels == 32
    assert pcnn.residual_block_1.dilation == 2
    assert pcnn.residual_block_2.out_channels == 32
    assert pcnn.residual_block_2.dilation == 3
    assert pcnn.max_pool.pool_size == (3,)
    assert pcnn.max_pool.strides == (2,)
    assert pcnn.linear.units == 2
    assert pcnn.linear.activation.__name__ == "softmax"
    assert pcnn.max_pool_size == 3


def test_prot_cnn_call():
    """Test that ProtCNN call method works as expected."""
    # Arrange
    pcnn = ProtCNN(conv_out_channels=32, num_classes=2, res_kernel_size=3, max_pool_size=3)

    # Act # Assert
    assert pcnn(tf.ones((1, 100, 20))).shape == (1, 2)


def test_prot_cnn_build():
    """Test that ProtCNN build method works as expected."""
    # Arrange
    pcnn = ProtCNN(conv_out_channels=32, num_classes=2, res_kernel_size=3, max_pool_size=3)

    # Act
    pcnn.build((None, 100, 20))

    # Assert
    assert pcnn.conv_1.built
    assert pcnn.residual_block_1.built
    assert pcnn.residual_block_2.built
    assert pcnn.max_pool.built
    assert pcnn.flatten.built
    assert pcnn.linear.built


def test_prot_cnn_get_config_from_config_returns_same_object():
    """Test that ProtCNN get_config_from_config method returns same object."""
    # Arrange
    pcnn = ProtCNN(
        conv_out_channels=32, num_classes=2, name="pcnn", res_kernel_size=3, max_pool_size=3
    )
    config = pcnn.get_config()

    # Act
    pcnn_2 = ProtCNN.from_config(config=config)

    # Assert
    assert pcnn_2.get_config() == config
