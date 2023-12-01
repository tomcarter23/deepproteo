from deepproteo.model import ProtCNN


def test_prot_cnn():

    pcnn = ProtCNN(conv_out_channels=32, num_classes=2)
    pcnn.build((None, 100, 20))
    print(pcnn.summary())


if __name__ == "__main__":
    test_prot_cnn()