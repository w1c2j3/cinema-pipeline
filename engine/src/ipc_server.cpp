#include "cinema_engine/backend.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <csignal>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <sys/socket.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

std::atomic<bool> g_running{true};
int g_listen_fd = -1;

void HandleSignal(int /*sig*/) {
  g_running = false;
  if (g_listen_fd >= 0) {
    shutdown(g_listen_fd, SHUT_RDWR);
  }
}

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

bool ReadFrame(int fd, std::string* payload) {
  uint32_t net_len = 0;
  if (!ReadExact(fd, &net_len, sizeof(net_len))) return false;
  const uint32_t msg_len = ntohl(net_len);
  if (msg_len > 64U * 1024U * 1024U) return false;
  payload->resize(msg_len);
  return msg_len == 0 || ReadExact(fd, payload->data(), msg_len);
}

bool WriteFrame(int fd, const std::string& payload) {
  const uint32_t net_len = htonl(static_cast<uint32_t>(payload.size()));
  if (!WriteExact(fd, &net_len, sizeof(net_len))) return false;
  return payload.empty() || WriteExact(fd, payload.data(), payload.size());
}

void HandleClient(int client_fd, cinema::engine::InferenceBackend* backend) {
  std::string raw_req;
  while (g_running && ReadFrame(client_fd, &raw_req)) {
    cinema::engine::RpcRequest req;
    cinema::engine::RpcResponse resp;
    if (!req.ParseFromString(raw_req)) {
      resp.set_ok(false);
      resp.set_error("Failed to parse RpcRequest protobuf");
    } else {
      resp.set_request_id(req.request_id());
      std::string err;
      bool ok = true;
      switch (req.payload_case()) {
        case cinema::engine::RpcRequest::kClusterInfo: {
          backend->GetClusterInfo(resp.mutable_cluster_info());
          break;
        }
        case cinema::engine::RpcRequest::kLoadModel: {
          ok = backend->LoadModel(req.load_model(), resp.mutable_load_model(), &err);
          break;
        }
        case cinema::engine::RpcRequest::kRenderShot: {
          ok = backend->RenderShot(req.render_shot(), resp.mutable_render_shot(), &err);
          break;
        }
        case cinema::engine::RpcRequest::kShutdown: {
          resp.mutable_shutdown()->set_ok(true);
          g_running = false;
          if (g_listen_fd >= 0) shutdown(g_listen_fd, SHUT_RDWR);
          break;
        }
        default: {
          ok = false;
          err = "Empty RpcRequest payload";
          break;
        }
      }
      resp.set_ok(ok);
      if (!ok) resp.set_error(err);
    }

    std::string raw_resp;
    resp.SerializeToString(&raw_resp);
    if (!WriteFrame(client_fd, raw_resp)) break;
  }
  close(client_fd);
}

}  // namespace

int main(int argc, char** argv) {
  GOOGLE_PROTOBUF_VERIFY_VERSION;
  std::signal(SIGINT, HandleSignal);
  std::signal(SIGTERM, HandleSignal);

  std::string socket_path = "/tmp/cinema_engine.sock";
  std::string topology = "rocm_mi250_8gcd_bf16";

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--socket" && i + 1 < argc) {
      socket_path = argv[++i];
    } else if (arg == "--topology" && i + 1 < argc) {
      topology = argv[++i];
    }
  }

  unlink(socket_path.c_str());
  g_listen_fd = socket(AF_UNIX, SOCK_STREAM, 0);
  if (g_listen_fd < 0) {
    std::perror("socket");
    return 1;
  }

  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  if (socket_path.size() >= sizeof(addr.sun_path)) {
    std::cerr << "Socket path too long: " << socket_path << "\n";
    close(g_listen_fd);
    return 1;
  }
  std::strncpy(addr.sun_path, socket_path.c_str(), sizeof(addr.sun_path) - 1);

  if (bind(g_listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    std::perror("bind");
    close(g_listen_fd);
    return 1;
  }
  if (listen(g_listen_fd, 64) != 0) {
    std::perror("listen");
    close(g_listen_fd);
    return 1;
  }

  auto backend = cinema::engine::CreateBackend(topology);
  std::cout << "READY " << socket_path << " topology=" << topology << std::endl;

  std::vector<std::thread> workers;
  while (g_running) {
    int cfd = accept(g_listen_fd, nullptr, nullptr);
    if (cfd < 0) {
      if (!g_running) break;
      continue;
    }
    workers.emplace_back(HandleClient, cfd, backend.get());
  }

  for (auto& t : workers) {
    if (t.joinable()) t.join();
  }
  close(g_listen_fd);
  unlink(socket_path.c_str());
  google::protobuf::ShutdownProtobufLibrary();
  return 0;
}
