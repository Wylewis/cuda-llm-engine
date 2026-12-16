// El arreglo en la GPU: lo que se sube es lo que se baja, y al moverlo la
// memoria cambia de dueno, sin copiarse y sin liberarse dos veces.

#include <cstdint>
#include <utility>
#include <vector>

#include "expect.h"
#include "src/engine/gpu_buffer.h"

using engine::gpu::Buffer;

int main() {
  const Buffer<float> empty;
  EXPECT_TRUE(empty.data() == nullptr && empty.size() == 0);
  const Buffer<float> no_values(0);
  EXPECT_TRUE(no_values.data() == nullptr && no_values.size() == 0);

  const std::vector<float> values = {1.5f, -2.f, 3.25f, 4.f, 5.f};
  Buffer<float> buffer(values.data(), values.size());
  EXPECT_TRUE(buffer.data() != nullptr && buffer.size() == 5);
  std::vector<float> back(5, 99.f);
  buffer.download(back.data(), back.size());
  EXPECT_TRUE(back == values);

  // Subir menos valores cambia solo el principio del arreglo.
  const float replacement[] = {7.f, 8.f};
  buffer.upload(replacement, 2);
  buffer.download(back.data(), back.size());
  EXPECT_TRUE((back == std::vector<float>{7.f, 8.f, 3.25f, 4.f, 5.f}));

  // Bajar menos valores no toca el resto del arreglo del host.
  std::vector<float> partial(5, 99.f);
  buffer.download(partial.data(), 3);
  EXPECT_TRUE((partial == std::vector<float>{7.f, 8.f, 3.25f, 99.f, 99.f}));

  float* const address = buffer.data();
  Buffer<float> moved(std::move(buffer));
  EXPECT_TRUE(moved.data() == address && moved.size() == 5);
  EXPECT_TRUE(buffer.data() == nullptr && buffer.size() == 0);

  // El destino de una asignacion libera lo que tenia y se queda con lo otro.
  Buffer<float> target(3);
  target = std::move(moved);
  EXPECT_TRUE(target.data() == address && target.size() == 5);
  EXPECT_TRUE(moved.data() == nullptr && moved.size() == 0);
  target.download(back.data(), back.size());
  EXPECT_TRUE((back == std::vector<float>{7.f, 8.f, 3.25f, 4.f, 5.f}));

  // Los tokens del modelo son de 16 bits.
  const std::vector<std::uint16_t> tokens = {0, 1023, 65535};
  const Buffer<std::uint16_t> device_tokens(tokens.data(), tokens.size());
  std::vector<std::uint16_t> tokens_back(3, 7);
  device_tokens.download(tokens_back.data(), tokens_back.size());
  EXPECT_TRUE(tokens_back == tokens);

  return test::finish("gpu_buffer_test");
}
