from ..layer.prot_cnn import ProtCNN
from .protein_model import ProteinModel


def test_protein_model_instantiates_correctly_with_protcnn():
    """Test that ProteinModel is instantiated correctly."""
    # Arrange
    model = ProtCNN(conv_out_channels=32, num_classes=2, res_kernel_size=3, max_pool_size=3)
    input_name = "input_name"
    input_data_shape = (100, 20)
    output_name = "output_name"

    # Act
    prot_model = ProteinModel(
        model=model,
        input_name=input_name,
        input_data_shape=input_data_shape,
        output_name=output_name,
    )

    # Assert
    assert prot_model.model == model
    assert prot_model.input_name == input_name
    assert prot_model.input_data_shape == input_data_shape
    assert prot_model.output_name == output_name


def test_protein_model_get_config_from_config_returns_same_object():
    """Test that ProteinModel get_config_from_config returns same object."""
    # Arrange
    model = ProtCNN(conv_out_channels=32, num_classes=2, res_kernel_size=3, max_pool_size=3)
    input_name = "input_name"
    input_data_shape = (100, 20)
    output_name = "output_name"
    prot_model = ProteinModel(
        model=model,
        input_name=input_name,
        input_data_shape=input_data_shape,
        output_name=output_name,
    )

    # Act
    prot_model_new = ProteinModel.from_config(config=prot_model.get_config())

    # Assert
    assert prot_model_new.model.__class__.__name__ == prot_model.model.__class__.__name__
    assert prot_model_new.input_name == prot_model.input_name
    assert prot_model_new.input_data_shape == prot_model.input_data_shape
    assert prot_model_new.output_name == prot_model.output_name
