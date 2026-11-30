PyMOL with GPU ray tracing, portable version

Start PyMOL:
  Windows: double-click PyMOL-GPU.bat
  macOS:   double-click PyMOL-GPU.command
  Linux:   run ./PyMOL-GPU.sh

Nothing is installed and no admin rights are needed. Everything stays in
this folder, and any other PyMOL on this computer keeps working as before.
To remove it, delete the folder.

The first start takes up to a minute. Later starts are quick.

Ray tracing (the ray command, or png with ray=1) runs on the graphics card.
Type "set ray_gpu, 0" to use the normal CPU ray tracer, "set ray_gpu, 1" to
switch back. Loading a .pse session does not change this.

Windows: if Windows asks whether to run the file, click "Run" (or "More
info", then "Run anyway").
macOS: if macOS says the file cannot be opened, open System Settings,
Privacy & Security, scroll down and click "Open Anyway".

Source, license and details: https://github.com/ALex5-3/pymol-open-source-RayGPU
LICENSE.txt is the Open-Source PyMOL license (Schrodinger, LLC).
