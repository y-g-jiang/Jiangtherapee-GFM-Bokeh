using System;
using System.IO;
using System.Diagnostics;
using System.Windows.Forms;
class App {
    [STAThread]
    static void Main(string[] args) {
        string root=AppDomain.CurrentDomain.BaseDirectory;
        string cfg=Path.Combine(root,".runtime","local.env");
        try {
            if(File.Exists(cfg))foreach(string line in File.ReadAllLines(cfg)){
                int split=line.IndexOf('=');
                if(split>0)Environment.SetEnvironmentVariable(line.Substring(0,split),line.Substring(split+1));
            }
            string runtime=Environment.GetEnvironmentVariable("BOKEH_HOME")??Path.Combine(root,".runtime");
            string py=Environment.GetEnvironmentVariable("BOKEH_PYTHON")??Path.Combine(root,@".venv\Scripts\pythonw.exe");
            if(!File.Exists(py))throw new FileNotFoundException("Run setup.cmd before opening Bokeh Lab.");
            string temp=Path.Combine(runtime,"tmp");
            Directory.CreateDirectory(temp);
            Environment.SetEnvironmentVariable("TEMP",temp);
            Environment.SetEnvironmentVariable("TMP",temp);
            foreach(string key in new[]{"HF_HOME","TORCH_HOME","MPLCONFIGDIR","NUMBA_CACHE_DIR","TORCHINDUCTOR_CACHE_DIR"}){
                Environment.SetEnvironmentVariable(key,Path.Combine(runtime,"cache",key));
            }
            Environment.SetEnvironmentVariable("OMP_NUM_THREADS","4");
            Environment.SetEnvironmentVariable("OPENBLAS_NUM_THREADS","1");
            var p=new ProcessStartInfo(py);
            p.WorkingDirectory=root;
            p.UseShellExecute=false;
            p.Arguments="-B -m bokeh.launch";
            if(args.Length>0 && File.Exists(args[0]))p.Arguments+=" \""+Path.GetFullPath(args[0])+"\"";
            Process.Start(p);
        }catch(Exception ex){MessageBox.Show(ex.Message,"Bokeh Lab");}
    }
}
