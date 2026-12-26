"""Exercise both spatial grids with real decoder loading and encoder inputs."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from models.codec import Codec
from models.rae.src.stage1.decoders import GeneralDecoder
from models.rae.src.stage1.decoders.utils import ViTMAEConfig


class CodecResolution(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_matching_decoder_and_encoder_grids(self):
        for image_size in [256, 512]:
            with self.subTest(image_size=image_size), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root/'preprocessor_config.json').write_text(json.dumps(
                    dict(image_mean=[.5]*3, image_std=[.25]*3)))
                side = image_size//16
                torch.save(dict(mean=torch.zeros(1, 768, side, side), var=torch.ones(1, 768, side, side)), root/'stats.pt')
                config = ViTMAEConfig(hidden_size=768, decoder_hidden_size=16,
                    decoder_num_hidden_layers=1, decoder_num_attention_heads=2,
                    decoder_intermediate_size=32, image_size=image_size, patch_size=16)
                reference = GeneralDecoder(config, num_patches=side**2).eval()
                torch.save(reference.state_dict(), root/'decoder.pt')
                paths = dict(encoder=str(root), latent_stats=str(root/'stats.pt'), decoder=str(root/'decoder.pt'))
                with patch('models.codec.ViTMAEConfig.from_json_file', return_value=config):
                    codec = Codec(paths, 'cpu', image_size=image_size)
                    image = codec.decode(torch.randn(1, side**2, 768))
                self.assertEqual(tuple(image.shape), (1, image_size, image_size, 3))
                self.assertEqual(image.dtype, torch.uint8)
                self.assertEqual(codec.decoder.num_patches, side**2)
                self.assertEqual(codec.decoder.config.image_size, image_size)
                with self.assertRaises(ValueError):
                    codec.decode(torch.zeros(1, (48-side)**2, 768))
                class Encoder(torch.nn.Module):
                    def forward(self, pixels):
                        self.seen = tuple(pixels.shape)
                        return type('Output', (), dict(last_hidden_state=torch.zeros(len(pixels), side**2+5, 768)))()
                codec.encoder = Encoder()
                tokens, cls = codec.encode(torch.zeros(1, image_size, image_size, 3, dtype=torch.uint8))
                self.assertEqual(codec.encoder.seen, (1, 3, side*14, side*14))
                self.assertEqual(tuple(tokens.shape), (1, side**2, 768))
                self.assertEqual(tuple(cls.shape), (1, 1, 768))

    def test_reject_spatial_statistics_from_other_resolution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'preprocessor_config.json').write_text(json.dumps(dict(image_mean=[.5]*3, image_std=[.25]*3)))
            torch.save(dict(mean=None, var=torch.ones(1, 768, 16, 16)), root/'stats.pt')
            with self.assertRaisesRegex(ValueError, 'do not match 512px'):
                Codec(dict(encoder=str(root), latent_stats=str(root/'stats.pt')), 'cpu', image_size=512)


if __name__ == '__main__':
    unittest.main()
