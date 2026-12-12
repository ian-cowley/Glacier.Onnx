# Conformance Test Fixtures

This directory holds real upstream ONNX Model Zoo and TensorFlow Lite models plus deterministic seeded (`seed=1234`) input/output binary goldens generated offline via `onnxruntime` and `ai-edge-litert`.

## Upstream Sources and Licenses

| Model | Source URL | License |
| :--- | :--- | :--- |
| `mnist-12.onnx` | `https://github.com/onnx/models/raw/main/validated/vision/classification/mnist/model/mnist-12.onnx` | Apache-2.0 |
| `mnist-12-int8.onnx` | `https://github.com/onnx/models/raw/main/validated/vision/classification/mnist/model/mnist-12-int8.onnx` | Apache-2.0 |
| `squeezenet1.0-12-int8.onnx` | `https://github.com/onnx/models/raw/main/validated/vision/classification/squeezenet/model/squeezenet1.0-12-int8.onnx` | Apache-2.0 |
| `mobilenet_v1_0.25_128.tflite` | `https://storage.googleapis.com/download.tensorflow.org/models/mobilenet_v1_2018_08_02/mobilenet_v1_0.25_128.tgz` | Apache-2.0 |
| `mobilenet_v1_0.25_128_quant.tflite` | `https://storage.googleapis.com/download.tensorflow.org/models/mobilenet_v1_2018_08_02/mobilenet_v1_0.25_128_quant.tgz` | Apache-2.0 |

## File Inventory and SHA-256 Checksums

| File | Bytes | SHA-256 |
| :--- | ---: | :--- |
| `generate_goldens.py` | 3749 | `cceee7087bebcbfddd529a4304759816443def15c9c4c515c87af8995152c995` |
| `mnist-12.onnx` | 26143 | `5c688690f8bacf667d4c2074af5ad0646ca328d7ab03eccf944a65b320171bdd` |
| `mnist-12.input.bin` | 3136 | `219550074313e4cc86d1c46b57ec7c105ab64036d09d7cf438584c8fc3851e7d` |
| `mnist-12.input.json` | 139 | `4777aed6deb6b3779cb942a468875be7c72d0dfbb539d70bb285afc18ec244fc` |
| `mnist-12.golden.bin` | 40 | `05afe1bbbdc450d8e04d7596951ad3b83c4ac91824bfd33bf4f62d684ad04d20` |
| `mnist-12.golden.json` | 132 | `40942408b342e4f591567964372dcce248881be09df415c731fbeaa42dbbd7fe` |
| `mnist-12-int8.onnx` | 10969 | `5eac0752eecf4991a5e4157cf31a186f2c61090494019e87979ac17df1dae253` |
| `mnist-12-int8.input.bin` | 3136 | `219550074313e4cc86d1c46b57ec7c105ab64036d09d7cf438584c8fc3851e7d` |
| `mnist-12-int8.input.json` | 139 | `4777aed6deb6b3779cb942a468875be7c72d0dfbb539d70bb285afc18ec244fc` |
| `mnist-12-int8.golden.bin` | 40 | `2c34ce1df23b838c5abf2a7f6437cca3d3067ed509ff25f11df6b11b582b51eb` |
| `mnist-12-int8.golden.json` | 132 | `40942408b342e4f591567964372dcce248881be09df415c731fbeaa42dbbd7fe` |
| `squeezenet1.0-12-int8.onnx` | 1293388 | `3da17dfad1b7ba23c93fac6dbf49f6db78cd42f7519e915a2e27d37c5c0a972b` |
| `squeezenet1.0-12-int8.input.bin` | 602112 | `3535670a66d4b4e0d3c6046c14da4eb6a07ea0f5f70eaca458f094ec45581cb4` |
| `squeezenet1.0-12-int8.input.json` | 141 | `c77c7ecbca083ca75adce2a3794cc88443c000788e9e3b02d1712b6ac306cdeb` |
| `squeezenet1.0-12-int8.golden.bin` | 4000 | `892402d7a62aa68d774a1de2ec31126d26b6ebf094f6921d4638136c24bff07c` |
| `squeezenet1.0-12-int8.golden.json` | 146 | `d1a16da18330c4a39d9248231d185d1decba770a12923c2cee4f899580a86d97` |
| `mobilenet_v1_0.25_128.tflite` | 1883272 | `0a0a478e343a22870db7df88f222728d9b08135cd7bee9bb6edd1b5c4d96f2e0` |
| `mobilenet_v1_0.25_128.input.bin` | 196608 | `4a8f827b4b6109db0c8823c7c5d37da1bc9d361be3064467f5a765b880825a44` |
| `mobilenet_v1_0.25_128.input.json` | 140 | `cd712dc5225144c3e2c1b38f0ee4b542e32a35d6d8305a057a5c49d2f0ca29c3` |
| `mobilenet_v1_0.25_128.golden.bin` | 4004 | `b3033a80cbeb39a90418ecacb102f9721970642cd13a1f4a244a77805cf8102e` |
| `mobilenet_v1_0.25_128.golden.json` | 151 | `4eb3e3d7ae986ee285b7f34496c6e9e1d3eeefe26f231407c5b59ae1c44610f0` |
| `mobilenet_v1_0.25_128_quant.tflite` | 497264 | `3799e7cdb3ec44beacaf47ef5c884111c919e51bb50b34ac836244b08d4b953b` |
| `mobilenet_v1_0.25_128_quant.input.bin` | 49152 | `52505ef42945b4251c6a08086176efaadf0d43bf7a3910b2ac667b8c1c020c91` |
| `mobilenet_v1_0.25_128_quant.input.json` | 146 | `ccb66897f0ee15357da556581dfaf42de237cc4eae1daf38479edb39b5422dfa` |
| `mobilenet_v1_0.25_128_quant.golden.bin` | 1001 | `fbc3d2ec40cc208791d618173c18f6892850fcc423c477b04ad6fcafd8158bbc` |
| `mobilenet_v1_0.25_128_quant.golden.json` | 156 | `323b05268c58868cce862305edf8b9a9322e701ab9e08d8686115df03827d321` |
