import torch
import torch.nn as nn
import torch.nn.functional as F


class SiameseNetwork(nn.Module):
    """
    Siamese Neural Network for signature verification.

    Two identical CNNs share weights and process both signature images.
    The L1 distance between their feature vectors is passed to a
    classifier that outputs a similarity score.
    """

    def __init__(self):
        super(SiameseNetwork, self).__init__()

        # Feature extractor (CNN backbone)
        self.cnn = FeatureExtractor()

        # Fully connected classifier (improved)
        self.fc = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1)
        )

    def forward(self, x, y):
        """
        Args:
            x: Tensor (batch, 1, 64, 64) — first signature image
            y: Tensor (batch, 1, 64, 64) — second signature image

        Returns:
            Tensor (batch, 1) — similarity logit
        """

        # Feature vectors from CNN
        v1 = self.cnn(x)
        v2 = self.cnn(y)

        # 🔥 Normalize embeddings (important for better similarity learning)
        v1 = F.normalize(v1, p=2, dim=1)
        v2 = F.normalize(v2, p=2, dim=1)

        # L1 distance between feature vectors
        z = torch.abs(v1 - v2)

        # Final similarity score
        return self.fc(z)


class FeatureExtractor(nn.Module):
    """
    CNN that maps a signature image to a 128-dimensional feature vector.

    Improvements:
        - Batch Normalization added for stable training
        - LeakyReLU for better gradient flow
        - Dropout for reducing overfitting
    """

    def __init__(self):
        super(FeatureExtractor, self).__init__()

        # First convolution block
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1   = nn.BatchNorm2d(32)

        # Second convolution block
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2   = nn.BatchNorm2d(64)

        # Third convolution block
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3   = nn.BatchNorm2d(128)

        # Pooling layer
        self.pool = nn.MaxPool2d(2, 2)

        # Fully connected layer
        self.fc1 = nn.Linear(128 * 8 * 8, 128)

        # Dropout for regularization
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        """
        Forward pass:
            64x64 -> conv -> pool -> 32x32
            32x32 -> conv -> pool -> 16x16
            16x16 -> conv -> pool -> 8x8
        """

        x = self.pool(F.leaky_relu(self.bn1(self.conv1(x)), 0.1))
        x = self.pool(F.leaky_relu(self.bn2(self.conv2(x)), 0.1))
        x = self.pool(F.leaky_relu(self.bn3(self.conv3(x)), 0.1))

        x = x.view(x.size(0), -1)

        x = F.relu(self.fc1(x))
        x = self.dropout(x)

        return x


# Keep old class names as aliases so existing code doesn't break
snn = SiameseNetwork
cnn = FeatureExtractor