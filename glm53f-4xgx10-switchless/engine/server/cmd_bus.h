// Lightweight zero-idle-GPU TCP control bus: rank 0 broadcasts engine commands to ranks 1..3.
#pragma once
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <chrono>
#include <vector>

namespace srv {

inline bool read_exact(int fd, void* buf, size_t n) {
  uint8_t* p = static_cast<uint8_t*>(buf);
  while (n > 0) {
    ssize_t r = ::recv(fd, p, n, 0);
    if (r <= 0) return false;
    p += r;
    n -= (size_t)r;
  }
  return true;
}

inline bool write_exact(int fd, const void* buf, size_t n) {
  const uint8_t* p = static_cast<const uint8_t*>(buf);
  while (n > 0) {
    ssize_t w = ::send(fd, p, n, MSG_NOSIGNAL);
    if (w <= 0) return false;
    p += w;
    n -= (size_t)w;
  }
  return true;
}

inline std::string parse_rank0_ip(const std::string& fleet_path) {
  std::ifstream ifs(fleet_path);
  std::string line, hostname, fallback;
  while (std::getline(ifs, line)) {
    auto eq = line.find('=');
    if (eq == std::string::npos) continue;
    std::string k = line.substr(0, eq), v = line.substr(eq + 1);
    while (!k.empty() && (k.back() == ' ' || k.back() == '\t')) k.pop_back();
    while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
    while (!v.empty() && (v.back() == '\r' || v.back() == '\n' || v.back() == ' ')) v.pop_back();
    if (k == "RANK0_HOSTNAME") hostname = v;
    else if (fallback.empty() && (k == "RANK0_NEXT_IP0" || k == "RANK0_IP" || k == "HOST0" || k == "IP0" || k == "RANK0")) fallback = v;
  }
  if (!hostname.empty()) return hostname;
  return fallback.empty() ? "127.0.0.1" : fallback;
}

class CmdBus {
 public:
  void init(int rank, int nranks, const std::string& rank0_ip, int port) {
    rank_ = rank;
    nranks_ = nranks;
    if (rank == 0) {
      int srv = ::socket(AF_INET, SOCK_STREAM, 0);
      int one = 1;
      ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
      sockaddr_in addr{};
      addr.sin_family = AF_INET;
      addr.sin_port = htons((uint16_t)port);
      addr.sin_addr.s_addr = INADDR_ANY;
      if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(srv, 16) != 0) {
        perror("CmdBus bind/listen");
        std::abort();
      }
      peers_.assign(nranks, -1);
      for (int i = 1; i < nranks; ++i) {
        int c = ::accept(srv, nullptr, nullptr);
        if (c < 0) { perror("CmdBus accept"); std::abort(); }
        ::setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        uint32_t r = 0;
        if (!read_exact(c, &r, 4) || (int)r < 1 || (int)r >= nranks) {
          fprintf(stderr, "CmdBus bad worker rank %u\n", r);
          std::abort();
        }
        peers_[r] = c;
      }
      ::close(srv);
      fprintf(stderr, "[rank 0] CmdBus connected %d workers on :%d\n", nranks - 1, port);
    } else {
      struct addrinfo hints{}, *res = nullptr;
      hints.ai_family = AF_INET;
      hints.ai_socktype = SOCK_STREAM;
      std::string port_str = std::to_string(port);
      if (::getaddrinfo(rank0_ip.c_str(), port_str.c_str(), &hints, &res) != 0 || !res) {
        fprintf(stderr, "[rank %d] CmdBus failed to resolve %s:%d\n", rank, rank0_ip.c_str(), port);
        std::abort();
      }
      sockaddr_in addr{};
      std::memcpy(&addr, res->ai_addr, sizeof(addr));
      ::freeaddrinfo(res);
      for (int tries = 0; tries < 6000; ++tries) {
        int c = ::socket(AF_INET, SOCK_STREAM, 0);
        if (::connect(c, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
          int one = 1;
          ::setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
          uint32_t r = (uint32_t)rank;
          if (write_exact(c, &r, 4)) {
            master_fd_ = c;
            return;
          }
        }
        ::close(c);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      }
      fprintf(stderr, "[rank %d] CmdBus failed to connect to %s:%d\n", rank, rank0_ip.c_str(), port);
      std::abort();
    }
  }

  void bcast_send(const void* data, uint64_t bytes) {
    for (int r = 1; r < nranks_; ++r) {
      if (!write_exact(peers_[r], &bytes, 8) || (bytes > 0 && !write_exact(peers_[r], data, bytes))) {
        fprintf(stderr, "[rank 0] CmdBus send to rank %d failed\n", r);
        std::abort();
      }
    }
  }

  bool bcast_recv(std::vector<uint8_t>& out) {
    uint64_t bytes = 0;
    if (!read_exact(master_fd_, &bytes, 8)) return false;
    out.resize((size_t)bytes);
    if (bytes > 0 && !read_exact(master_fd_, out.data(), (size_t)bytes)) return false;
    return true;
  }

  void close_all() {
    if (master_fd_ >= 0) { ::close(master_fd_); master_fd_ = -1; }
    for (int& fd : peers_) if (fd >= 0) { ::close(fd); fd = -1; }
  }

 private:
  int rank_ = 0, nranks_ = 4;
  int master_fd_ = -1;
  std::vector<int> peers_;
};

}  // namespace srv
