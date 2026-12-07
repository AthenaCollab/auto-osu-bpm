// AutoTimer-Setup.exe: runs the embedded Install-AutoTimer.ps1 in a console window.
// Built by installer\build.ps1 with the C# compiler that ships with Windows (.NET Framework 4).
using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;

[assembly: AssemblyTitle("AutoTimer Setup")]
[assembly: AssemblyProduct("AutoTimer")]
[assembly: AssemblyDescription("Installs AutoTimer, automatic osu! timing")]
[assembly: AssemblyVersion("1.4.0.0")]

class Setup
{
    static int Main(string[] args)
    {
        string ps1 = Path.Combine(Path.GetTempPath(), "AutoTimer-Install.ps1");
        using (Stream s = Assembly.GetExecutingAssembly().GetManifestResourceStream("Install-AutoTimer.ps1"))
        using (FileStream f = File.Create(ps1))
            s.CopyTo(f);
        string extra = "";
        foreach (string a in args)
            extra += " " + (a.Contains(" ") ? "\"" + a + "\"" : a);
        var psi = new ProcessStartInfo("powershell.exe",
            "-NoProfile -ExecutionPolicy Bypass -File \"" + ps1 + "\"" + extra) { UseShellExecute = false };
        int code;
        using (Process p = Process.Start(psi))
        {
            p.WaitForExit();
            code = p.ExitCode;
        }
        try { File.Delete(ps1); } catch { }
        Console.WriteLine();
        Console.WriteLine(code == 0 ? "AutoTimer is installed. Press Enter to close this window."
                                    : "Setup did not finish. Press Enter to close this window.");
        Console.ReadLine();
        return code;
    }
}
