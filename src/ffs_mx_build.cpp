// ffs_mx_build: compile an ONNX model into a MIGraphX program (.mxr) for the AMD GPU in this
// machine — the MIGraphX counterpart of `trtexec --onnx=... --saveEngine=...`.
//
//   ffs_mx_build <model.onnx> <out.mxr> [--fp16]
//
// The program is compiled with offload_copy OFF (the node owns device buffers) and saved in
// msgpack format. MIGraphX does not keep ONNX output names, so they are written next to it as
// <out.mxr>.outputs (one per line, in output order); the node reads that file so the
// disparity_output_name / links parameters keep using the ONNX names.
#include <migraphx/migraphx.hpp>

#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

namespace {

// Minimal protobuf reader: just enough to list ModelProto.graph(7).output(12).name(1).
struct Pb {
  const uint8_t* p;
  const uint8_t* e;

  bool varint(uint64_t& v) {
    v = 0;
    for (int shift = 0; shift < 64 && p < e; shift += 7) {
      const uint8_t b = *p++;
      v |= static_cast<uint64_t>(b & 0x7f) << shift;
      if (!(b & 0x80))
        return true;
    }
    return false;
  }

  // Calls f(field, data, len) for each length-delimited field; skips the rest.
  template <class F>
  bool each(F f) {
    while (p < e) {
      uint64_t key = 0;
      if (!varint(key))
        return false;
      const uint32_t field = static_cast<uint32_t>(key >> 3);
      switch (key & 7) {
        case 0: {
          uint64_t v;
          if (!varint(v))
            return false;
          break;
        }
        case 1:
          if (e - p < 8)
            return false;
          p += 8;
          break;
        case 5:
          if (e - p < 4)
            return false;
          p += 4;
          break;
        case 2: {
          uint64_t n = 0;
          if (!varint(n) || static_cast<uint64_t>(e - p) < n)
            return false;
          f(field, p, static_cast<size_t>(n));
          p += n;
          break;
        }
        default:
          return false;  // groups are not used by ONNX
      }
    }
    return true;
  }
};

std::vector<std::string> onnxOutputNames(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  const std::vector<uint8_t> buf((std::istreambuf_iterator<char>(f)),
                                 std::istreambuf_iterator<char>());
  std::vector<std::string> names;
  Pb model{buf.data(), buf.data() + buf.size()};
  const bool ok = model.each([&](uint32_t field, const uint8_t* d, size_t n) {
    if (field != 7)  // ModelProto.graph
      return;
    Pb graph{d, d + n};
    graph.each([&](uint32_t gf, const uint8_t* gd, size_t gn) {
      if (gf != 12)  // GraphProto.output
        return;
      Pb vi{gd, gd + gn};
      vi.each([&](uint32_t vf, const uint8_t* vd, size_t vn) {
        if (vf == 1)  // ValueInfoProto.name
          names.emplace_back(reinterpret_cast<const char*>(vd), vn);
      });
    });
  });
  if (!ok)
    names.clear();
  return names;
}

std::string dimsStr(const migraphx::shape& s) {
  std::string r;
  for (size_t d : s.lengths())
    r += (r.empty() ? "" : "x") + std::to_string(d);
  return r;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: " << argv[0] << " <model.onnx> <out.mxr> [--fp16]\n";
    return 2;
  }
  const std::string onnx = argv[1], out = argv[2];
  bool fp16 = false;
  for (int i = 3; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--fp16") {
      fp16 = true;
    } else {
      std::cerr << "unknown option: " << a << "\n";
      return 2;
    }
  }

  try {
    std::cout << "parsing " << onnx << std::endl;
    migraphx::program prog = migraphx::parse_onnx(onnx.c_str());

    const auto ps = prog.get_parameter_shapes();
    for (const char* n : ps.names())
      std::cout << "  IN  '" << n << "' [" << dimsStr(ps[n]) << "]" << std::endl;

    if (fp16) {
      std::cout << "quantizing to fp16" << std::endl;
      migraphx::quantize_fp16(prog);
    }

    std::cout << "compiling for gpu (this can take several minutes)" << std::endl;
    migraphx::compile_options co;
    co.set_offload_copy(false);
    prog.compile(migraphx::target("gpu"), co);

    migraphx::file_options fo;
    fo.set_file_format("msgpack");
    migraphx::save(prog, out.c_str(), fo);
    std::cout << "saved " << out << std::endl;

    const migraphx::shapes outs = prog.get_output_shapes();
    std::vector<std::string> names = onnxOutputNames(onnx);
    if (names.size() != outs.size()) {
      std::cerr << "warning: could not read " << outs.size()
                << " output names from the ONNX file; the node will use output_N" << std::endl;
      names.clear();
    }
    if (!names.empty()) {
      std::ofstream nf(out + ".outputs");
      for (const auto& n : names)
        nf << n << "\n";
      std::cout << "saved " << out << ".outputs" << std::endl;
    }
    for (size_t i = 0; i < outs.size(); ++i)
      std::cout << "  OUT '" << (names.empty() ? "output_" + std::to_string(i) : names[i])
                << "' [" << dimsStr(outs[i]) << "]" << std::endl;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << std::endl;
    return 1;
  }
  return 0;
}
