#include "cinema_engine.pb.h"

#include <arpa/inet.h>
#include <cstring>
#include <iostream>
#include <string>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

namespace {

bool ReadExact(int fd, void* buf, size_t n) {
  auto* p = static_cast<uint8_t*>(buf);
  size_t got = 0;
  while (got < n) {
    ssize_t r = recv(fd, p + got, n - got, 0);
    if (r <= 0) return false;
    got += static_cast<size_t>(r);
  }
  return true;
}

bool WriteExact(int fd, const void* buf, size_t n) {
  const auto* p = static_cast<const uint8_t*>(buf);
  size_t sent = 0;
  while (sent < n) {
    ssize_t w = send(fd, p + sent, n - sent, 0);
    if (w <= 0) return false;
    sent += static_cast<size_t>(w);
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  GOOGLE_PROTOBUF_VERIFY_VERSION;
  std::string socket_path = "/tmp/cinema_engine.sock";
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--socket" && i + 1 < argc) {
      socket_path = argv[++i];
    }
  }

  int fd = socket(AF_UNIX, SOCK_STREAM, 0);
  if (fd < 0) {
    std::perror("socket");
    return 1;
  }
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  std::strncpy(addr.sun_path, socket_path.c_str(), sizeof(addr.sun_path) - 1);
  if (connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    std::perror("connect");
    close(fd);
    return 1;
  }

  cinema::engine::RpcRequest req;
  req.set_request_id(1);
  req.mutable_cluster_info();
  std::string out;
  req.SerializeToString(&out);
  const uint32_t net_len = htonl(static_cast<uint32_t>(out.size()));
  if (!WriteExact(fd, &net_len, sizeof(net_len)) || !WriteExact(fd, out.data(), out.size())) {
    close(fd);
    return 1;
  }

  uint32_t resp_net_len = 0;
  if (!ReadExact(fd, &resp_net_len, sizeof(resp_net_len))) {
    close(fd);
    return 1;
  }
  std::string resp_raw(ntohl(resp_net_len), '\0');
  if (!ReadExact(fd, resp_raw.data(), resp_raw.size())) {
    close(fd);
    return 1;
  }

  cinema::engine::RpcResponse resp;
  resp.ParseFromString(resp_raw);
  std::cout << "ok=" << resp.ok()
            << " backend=" << resp.cluster_info().backend()
            << " bf16_locked=" << resp.cluster_info().full_precision_bf16_locked()
            << " devices=" << resp.cluster_info().devices_size() << "\n";
  for (const auto& d : resp.cluster_info().devices()) {
    std::cout << "  [" << d.logical_id() << "] phys=" << d.physical_gpu_id()
              << " gcd=" << d.gcd_index() << " " << d.name()
              << " vram=" << d.total_vram_mb() << "MB\n";
  }

  close(fd);
  google::protobuf::ShutdownProtobufLibrary();
  return 0;
}
