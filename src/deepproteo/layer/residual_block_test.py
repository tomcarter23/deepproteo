"""Test ResidualBlock class."""
import tensorflow as tf

from .residual_block import ResidualBlock


def test_residual_block_is_instantiated_correctly():
    """Test that ResidualBlock is instantiated correctly."""
    # Arrange # Act
    res_block = ResidualBlock(out_channels=64, kernel_size=3)

    # Assert
    assert res_block.name == "ResidualBlock"
    assert res_block.conv_1.name == "ResidualBlock_conv_1"
    assert res_block.conv_2.name == "ResidualBlock_conv_2"
    assert res_block.conv_1.filters == 64
    assert res_block.conv_1.kernel_size == (3,)
    assert res_block.conv_1.padding == "same"
    assert res_block.conv_1.use_bias is False
    assert res_block.conv_2.filters == 64
    assert res_block.conv_2.kernel_size == (3,)
    assert res_block.conv_2.padding == "same"
    assert res_block.conv_2.use_bias is False


def test_residual_block_call():
    """Test that ResidualBlock call method works as expected."""
    # Arrange
    res_block = ResidualBlock(out_channels=64, kernel_size=3)

    # Act # Assert
    assert res_block(tf.ones((1, 100, 64))).shape == (1, 100, 64)


def test_residual_block_build():
    """Test that ResidualBlock build method works as expected."""
    # Arrange
    res_block = ResidualBlock(out_channels=64, kernel_size=3)

    # Act
    res_block.build((None, 100, 20))

    # Assert
    assert res_block.conv_1.built
    assert res_block.conv_2.built
    assert res_block.batch_norm_1.built
    assert res_block.batch_norm_2.built


def test_residual_block_get_config_from_config_returns_same_object():
    """Test that ResidualBlock get_config_from_config method returns same object."""
    # Arrange
    res_block = ResidualBlock(out_channels=64, kernel_size=3)
    config = res_block.get_config()

    # Act
    res_block_2 = ResidualBlock.from_config(config=config)

    # Assert
    assert res_block_2.get_config() == config
