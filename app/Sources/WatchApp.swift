// The riir-infer-watch watchOS shell (plan 001 P4) — host plumbing only
// (BOUNDARY.md carve): one screen, one call into the Rust static lib's
// C-ABI seam, the CSV rendered as text. The pack path is editable because
// the SIMULATOR reads host paths directly; a device run provisions a pack
// subset into the app container instead (plan 001 P5, owner-gated).
import SwiftUI
import RiiwFFI

struct ContentView: View {
    @State private var packPath: String = "/Users/kat/git/riir-infer-watch/weights/Pack-of-Pups"
    @State private var steps: String = "1"
    @State private var output: String = "press run"
    @State private var running: Bool = false

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 8) {
                    TextField("pack dir", text: $packPath)
                        .textFieldStyle(.plain)
                        .font(.system(size: 12, design: .monospaced))
                    TextField("steps", text: $steps)
                        .textFieldStyle(.plain)
                        .font(.system(size: 12, design: .monospaced))
                    Button(running ? "running…" : "run") {
                        running = true
                        let path = packPath
                        let n = UInt32(steps) ?? 1
                        Task.detached {
                            let csv = Riiw.runSummary(packDir: path, steps: n)
                            await MainActor.run {
                                output = csv
                                running = false
                            }
                        }
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(running)
                    .onAppear {
                        if !running && output == "press run" {
                            running = true
                            let path = packPath
                            let n = UInt32(steps) ?? 1
                            Task.detached {
                                let csv = Riiw.runSummary(packDir: path, steps: n)
                                print("RIIW_CSV_BEGIN\n\(csv)\nRIIW_CSV_END")
                                let stamp = FileManager.default.temporaryDirectory
                                    .appendingPathComponent("riiw_out.csv")
                                try? csv.write(to: stamp, atomically: true, encoding: .utf8)
                                await MainActor.run {
                                    output = csv
                                    running = false
                                }
                            }
                        }
                    }
                    Text(output)
                        .font(.system(size: 10, design: .monospaced))
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .padding()
            }
            .navigationTitle("riiw stream")
        }
    }
}

/// The C-ABI seam (app/include/riiw.h, src/ffi.rs). Two-call contract:
/// first call with a null buffer learns the required size, second call
/// copies. Never trusts the seam beyond the documented contract.
enum Riiw {
    static func runSummary(packDir: String, steps: UInt32) -> String {
        // Contract (src/ffi.rs): negative-required-size means "retry with
        // this buffer"; INT32_MIN is the only hard refusal.
        let probe = packDir.withCString { cPath -> Int32 in
            riiw_p3_stream_summary(cPath, steps, nil, 0)
        }
        guard probe != Int32.min else {
            return "seam failed (INT32_MIN) — pack path wrong or instrument panicked"
        }
        var need = probe > 0 ? probe : -probe
        var buf = [CChar](repeating: 0, count: Int(need))
        var written = packDir.withCString { cPath -> Int32 in
            riiw_p3_stream_summary(cPath, steps, &buf, UInt32(need))
        }
        if written == Int32.min {
            return "seam failed (INT32_MIN) on copy"
        }
        while written < 0 {
            need = -written
            buf = [CChar](repeating: 0, count: Int(need))
            written = packDir.withCString { cPath -> Int32 in
                riiw_p3_stream_summary(cPath, steps, &buf, UInt32(need))
            }
            if written == Int32.min { return "seam failed (INT32_MIN) on retry" }
        }
        guard written > 0 else { return "seam wrote nothing (\(written))" }
        return String(cString: buf)
    }
}

@main
struct RiiwShellApp: App {
    var body: some Scene {
        WindowGroup { ContentView() }
    }
}
