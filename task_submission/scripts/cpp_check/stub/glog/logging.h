#pragma once
#include <iostream>
#include <sstream>
namespace stub_log { struct NullStream { template <class T> NullStream& operator<<(const T&) { return *this; } }; }
#define LOG(level) stub_log::NullStream()
#define CHECK(x) if (!(x)) { std::cerr << "CHECK failed: " #x << std::endl; }
