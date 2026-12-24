# CUDA_OCL - Exemple CUDA et OpenCL d'addition de tableaux complexes

## Architecture

- `src/main.c` : programme hote C11 compile avec GCC MinGW x64, responsable des allocations, copies, lancement, validation et liberation.
- `src/complex_types.h` : types `Real`, `Complex`, `GpuStatus` et structures C distinctes `ComplexCPUPtr` et `ComplexGPUPtr`. Le champ GPU est un pointeur opaque CUDA ou un handle OpenCL `cl_mem` selon `USE_OPENCL`.
- `src/gpu_utils.h` : prototypes C uniques des allocations, copies, initialisation, synchronisation, liberation et erreurs, identiques pour CUDA et OpenCL.
- `src/gpu_utils.c` : implementation commune compilee avec GCC C11 dans les deux projets ; `#ifdef USE_OPENCL` selectionne les appels backend. Les validations des arguments des fonctions memoire sont communes.
- `src/gpu_ocl_internal.h` : interface privee entre les utilitaires OpenCL (contexte, file) et le lanceur.
- `src/gpu_memory.h` et `src/cuda_memory.h` : headers de compatibilite redirigeant vers `gpu_utils.h`, sans implementation dupliquee.
- `src/kernel.h` : interface C typee commune aux deux backends (addition, soustraction, multiplication par un scalaire).
- `src/kernel.cu` : un seul wrapper C par operation, compile avec NVCC ou GCC en C (`-x c`). Aucun ifdef dans les wrappers.
- `src/gpu_launch.h` et `src/gpu_launch.c` : interface et implementation du lancement generique CUDA/OpenCL ; programme et cache des kernels OpenCL ; compilation dans la DLL CUDA par NVCC et dans l'executable OpenCL par GCC.
- `src/kernel_device.h` : corps unique du kernel, partage entre CUDA et OpenCL. OpenCL C est compile par le pilote a l'execution a partir de la source embarquee dans l'executable par CMake.
- `src/cuda_ocl_device.h` : couche de compatibilite device, syntaxe CUDA pour les indices, fonctions, synchronisation et types complexes. CMake l'ajoute avant le texte de `kernel_device.h` en mode OpenCL.
- `cmake/cuda/build_cuda.bat` : compilation de `cuda_kernels_fp32.dll` / `cuda_kernels_fp64.dll` et de leurs bibliotheques d'importation avec NVCC et MSVC x64. Le runtime CUDA partage est copie dans le repertoire de sortie.
- `cmake/cuda/CMakeLists.txt` : CMake pilote le batch puis compile et lie `main.c` et `gpu_utils.c` avec GCC MinGW en C11. Le .lib d'importation MSVC est directement utilisable par le GNU linker x64 dans la configuration testee.
- `cmake/ocl/CMakeLists.txt` : compile `main.c`, `gpu_utils.c`, `gpu_launch.c` et `kernel.cu` avec GCC C11 et lie le loader OpenCL et CLBlast. Il n'appelle ni NVCC ni cudart.

## Selection de la precision

Le `#define COMPLEX_PRECISION` dans `complex_types.h` vaut 64 par defaut. Les options de compilation fixent le meme define cote MinGW et cote NVCC.

Les deux DLL exportent le meme symbole `add_complex`. CMake choisit la bibliotheque d'importation associee a la precision. Ne pas renommer ou substituer manuellement une DLL FP32 par une DLL FP64 (ou inversement) : le nom de la fonction ne permet plus de detecter ce melange a la liaison.

| Valeur | Real | Complex | Taille complexe |
|---|---|---|---|
| 32 | float | cuFloatComplex (CUDA), struct x/y (OCL) | 8 octets |
| 64 | double | cuDoubleComplex (CUDA), struct x/y (OCL) | 16 octets |

Les structures de pointeurs ne sont pas proprietaires de la memoire. Le champ `.ptr` est accessible en C ; une conversion explicite peut contourner le typage et ne verifie pas la provenance. Les fonctions de copie recoivent des nombres d'elements, pas des octets ; l'appelant doit respecter la taille des allocations.

Exemple :

```c
ComplexGPUPtr d_a = {NULL};
ComplexCPUPtr a = {malloc(n * sizeof(Complex))};
GPU_CHECK(allocate_gpu(&d_a, n));
GPU_CHECK(copy_cpu_to_gpu(d_a, a, n));
// copy_cpu_to_gpu(a, d_a, n); // erreur de compilation
// d_a.ptr[0];                // erreur de compilation (type incomplet)
GPU_CHECK(free_gpu(&d_a));
free(a.ptr);
```

## Compilation CUDA seule (CMD)

Depuis `cmake\cuda` :

```bat
set CUDA_ARCH=sm_70
set COMPLEX_PRECISION=64
build_cuda.bat
set COMPLEX_PRECISION=32
build_cuda.bat
```

La sortie est dans `cmake\cuda\bin`. `CUDA_ARCH` est facultatif (sinon NVCC choisit son architecture par defaut). On peut passer un autre repertoire de sortie au batch.

## Compilation complete avec CMake (CMD)

Depuis `cmake\cuda` :

```bat
cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release -DCUDA_ARCH=sm_70 -DCOMPLEX_PRECISION=64
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
build\bin\cuda_add.exe
cmake -S . -B build_fp32 -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release -DCUDA_ARCH=sm_70 -DCOMPLEX_PRECISION=32
cmake --build build_fp32 --parallel 2
ctest --test-dir build_fp32 --output-on-failure
build_fp32\bin\cuda_add.exe
```

Pour CLion, ouvrir le dossier `cmake/cuda`, choisir une toolchain MinGW x64 et ajouter les options CMake `-DCUDA_ARCH=sm_70` pour la TITAN V et `-DCOMPLEX_PRECISION=32` ou `64`. CMake utilise CUDA_PATH par defaut ; `-DCUDA_ROOT=...` permet de choisir explicitement un autre Toolkit.

## Compilation OpenCL (CMD ou CLion)

Depuis `cmake/ocl` :

```bat
cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release -DCOMPLEX_PRECISION=64
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
build\bin\ocl_add.exe
cmake -S . -B build_fp32 -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release -DCOMPLEX_PRECISION=32
cmake --build build_fp32 --parallel 2
ctest --test-dir build_fp32 --output-on-failure
build_fp32\bin\ocl_add.exe
```

Le projet OpenCL definit `USE_OPENCL=1` et `CL_TARGET_OPENCL_VERSION=120`. Ouvrir `cmake/ocl` dans CLion et choisir la toolchain MinGW. Les headers `CL/cl.h` et la bibliotheque OpenCL peuvent provenir d'un SDK OpenCL autonome ; `-DOPENCL_ROOT=...` permet de l'indiquer explicitement. Sur ce PC, ils sont fournis par CUDA 11.8. L'executable OpenCL ne depend pas de CUDA Runtime. Le pilote OpenCL et un GPU compatible sont requis. Le premier GPU disponible avec compilateur et precision choisie est selectionne (pas de repli CPU). FP64 exige le support du double sur le GPU. La compilation du kernel par le pilote utilise OpenCL C 1.2.

## Validation initiale du 23/12/2026 (avant le typage)

- Windows, NVIDIA TITAN V (compute capability 7.0).
- CUDA 11.8 ; MinGW GCC 11.2.0 ; Visual Studio 2019 (MSVC 14.29).
- Compilation autonome par le batch : OK.
- Compilation CMake (MinGW Makefiles) : OK.
- CTest : 1/1 test reussi.
- Execution de l'executable : PASS, 100003 complexes en double precision, erreur absolue maximale sur les composantes reelles et imaginaires = 0.
- Avertissement non bloquant de CUDA 11.8 dans `crt/host_defines.h` : redefinition de `__cdecl` lors de la compilation MinGW.
- Premier essai de NVCC avec Visual Studio 2026 refuse par CUDA 11.8 ; le batch a ete corrige pour privilegier le MSVC deja present dans PATH (VS2019 sur cette machine).

Cet exemple est un calcul neuf, pas un portage Fortran. La reference est calculee independamment sur CPU, dans la precision choisie. Il n'y a pas de dependance Python.

## Validation apres typage CPU/GPU et selection FP32/FP64

Sur la TITAN V (sm_70), avec CUDA 11.8, MSVC 2019 et MinGW 11.2, les deux compilations CMake (incluant le batch NVCC) et les deux tests CTest ont reussi :

| Precision | Octets par complexe | Nombre d'elements | Erreur maximale CPU/GPU | CTest |
|---|---:|---:|---:|---|
| FP32 | 8 | 100003 | 0 | PASS |
| FP64 | 16 | 100003 | 0 | PASS |

Les assertions de compilation verifient l'absence de conversion implicite, le refus des arguments CPU dans le wrapper CUDA et le refus des directions de copie incorrectes. Les symboles C et les noms de DLL different selon la precision. L'avertissement de redefinition de `__cdecl` subsiste dans le header NVIDIA, sans effet sur ces tests.

## Simplification de l'interface

Suppression de `detail::CUDA_ADD_COMPLEX_SYMBOL` : les symboles C sont declares et appeles directement. Le kernel additionne simplement les champs x et y, sans branche de compilation liee a la precision. La macro technique `CUDA_KERNELS_API` est conservee pour l'import/export DLL. Les deux builds CMake et tests CTest ont ete relances avec succes sur TITAN V : FP32 et FP64, 100003 elements et erreur maximale CPU/GPU nulle dans les deux cas.

## Conversion en C11

`main.cpp` a ete remplace par `main.c` apres validation de la nouvelle implementation. Les trois headers du projet sont compatibles avec C et C++ (NVCC). La memoire CPU utilise malloc/free ; la memoire GPU utilise les fonctions C typees. Les classes, references, exceptions et STL ont ete supprimees. Le code CUDA conserve seulement la syntaxe NVCC necessaire aux kernels et la liaison C de la DLL.

Les deux configurations CMake ont detecte GCC 11.2.0 et compile puis lie un executable C, avec CUDA 11.8 et MSVC 2019 pour la DLL. Sur TITAN V, CTest a reussi pour FP32 (100003 elements, erreur maximale 0) et FP64 (100003 elements, erreur maximale 0). Un essai GCC C11 avec appels volontairement incorrects a confirme les erreurs de compilation pour une copie CPU/GPU inversee, un pointeur CPU passe au kernel et un acces `d.ptr[0]` sur le type GPU incomplet. L'avertissement NVIDIA `__cdecl` est toujours non bloquant. La selection `COMPLEX_PRECISION` et les deux noms de DLL restent inchanges.

## Wrapper C unique

Suppression de `add_complex_fp32`, `add_complex_fp64` et du wrapper inline intermediaire. L'interface directe `add_complex(ComplexGPUPtr, ComplexGPUPtr, ComplexGPUPtr, size_t)` est exportee par les deux DLL : verification des exports avec objdump. Les structures C sont transmises par valeur entre GCC MinGW x64 et NVCC/MSVC x64. Les controles de pointeurs nuls, du cas vide et de taille de grille restent en place. Le choix de la bonne DLL se fait dans CMake ; une substitution manuelle de DLL ne sera plus detectee par le nom du symbole.

Validation : compilation/liage C11 et NVCC OK pour les deux versions ; CTest FP32 et FP64 PASS sur TITAN V, 100003 complexes, erreur maximale CPU/GPU 0. Le test negatif GCC rejette toujours les arguments CPU passes au kernel, les copies inversees et le dereferencement GPU. L'avertissement CUDA `__cdecl` reste non bloquant.

## Validation du backend OpenCL et non-regression CUDA

Windows, GCC MinGW 11.2, CUDA 11.8 pour le backend CUDA et headers/lib OpenCL 3.0 fournis par ce Toolkit pour le backend OpenCL. Le journal de compilation CMake confirme explicitement `gcc -x c -std=c11 -DUSE_OPENCL=1` pour `kernel.cu` ; l'executable OpenCL importe `OpenCL.dll`, `KERNEL32.dll` et `msvcrt.dll`, sans `cudart` ni DLL CUDA (verification objdump). Le pilote OpenCL selectionne NVIDIA TITAN V, et compile la source embarquee comme OpenCL C 1.2.

| Backend | Precision | Nombre d'elements | Erreur maximale CPU/GPU | CTest |
|---|---|---:|---:|---|
| CUDA | FP32 | 100003 | 0 | PASS |
| CUDA | FP64 | 100003 | 0 | PASS |
| OpenCL | FP32 | 100003 | 0 | PASS |
| OpenCL | FP64 | 100003 | 0 | PASS |

En mode OpenCL, GCC refuse aussi la copie inversee, le passage d'un pointeur CPU au kernel et le dereferencement `d.ptr[0]` (handle `cl_mem` opaque). L'initialisation OpenCL ne selectionne que des GPU avec compilateur et precision disponibles. Le test n'a pas ete effectue sur une carte AMD ou Intel ; aucune performance comparative n'est revendiquee. Le projet reste sans Python.

## Extraction des utilitaires GPU en C11

`gpu_utils.h` declare une seule interface C pour les deux backends (`extern "C"` si inclus en C++). `gpu_utils.c` contient les implementations d'allocation, copie, liberation, initialisation, synchronisation et gestion des erreurs. Les fonctions mémoire ont un seul corps et des validations communes ; `#ifdef USE_OPENCL` selectionne uniquement les appels natifs. Le contexte et la file OpenCL sont geres dans ce fichier ; `kernel.cu` conserve le programme, le kernel, sa compilation et son lancement. Les anciens headers sont conserves comme redirections de compatibilite.

Les deux CMakeLists compilent `gpu_utils.c` avec GCC C11. Verification `nm` : les fonctions sont des symboles C externes dans les executables CUDA et OpenCL. Les copies inversees sont toujours refusees par GCC dans les deux modes. Sur TITAN V, les quatre configurations CUDA FP32/FP64 et OpenCL FP32/FP64 ont ete recompilees et executees : 100003 complexes, erreur maximale CPU/GPU 0, CTest PASS dans chaque cas. L'avertissement CUDA `__cdecl` reste non bloquant. Aucun test AMD/Intel n'a ete effectue.

## Porter de nombreux kernels CUDA vers OpenCL

Objectif : maintenir une seule source de kernels et non deux implementations.
Un binaire CUDA ne peut pas etre execute par OpenCL ; c'est la source CUDA
compatible C qui est compilee par les deux compilateurs.

Exemple de kernel portable :

```c
__global__ void add_complex_kernel(GPU_GLOBAL const Complex* a,
                                   GPU_GLOBAL const Complex* b,
                                   GPU_GLOBAL Complex* c,
                                   GpuCount n)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i].x = a[i].x + b[i].x;
        c[i].y = a[i].y + b[i].y;
    }
}
```

Les deux adaptations de signature sont `GPU_GLOBAL` (vide en CUDA,
`__global` en OpenCL) pour les pointeurs vers la memoire globale et
`GpuCount` pour les tailles passees par valeur (size_t CUDA, ulong OpenCL).
Le wrapper OpenCL passe un `cl_ulong` correspondant. Les indices locaux
peuvent rester en size_t. Les pointeurs des fonctions device doivent aussi
avoir le bon espace d'adressage (global, local ou prive).

La couche device traduit automatiquement :

| Syntaxe CUDA conservee | Equivalent OpenCL C |
|---|---|
| __global__ | __kernel |
| __device__, __host__, __forceinline__ | fonctions C, inline |
| blockIdx, threadIdx, blockDim, gridDim (.x/.y/.z) | get_group_id, get_local_id, get_local_size, get_num_groups |
| __shared__ (tableau statique au niveau du kernel) | __local |
| __syncthreads() | barrier avec fences local et global |
| cuFloatComplex, make_cuFloatComplex, cuCaddf, cuCsubf, cuCmulf, cuConjf, cuCabsf, cuCrealf, cuCimagf | float2 et fonctions inline |
| cuDoubleComplex et equivalents doubles sans suffixe f | double2 et fonctions inline en FP64 |

Pour ajouter un kernel 1D independant :

1. Ajouter sa definition CUDA compatible C dans `kernel_device.h` ; garder
   son nom, ses indices et ses calculs et adapter les pointeurs/arguments.
2. Declarer son wrapper C dans `kernel.h`.
3. Dans `kernel.cu`, construire le tableau commun `GpuKernelArg` contenant taille et adresse de chaque
   argument (adresse du handle cl_mem pour un buffer, adresse de la valeur
   pour un scalaire), puis retourner
   `gpu_launch_1d(GPU_KERNEL(nom_du_kernel), n, args, nombre_arguments)`.
4. Recompiler les deux projets et valider contre une reference CPU.

Le programme OpenCL est compile une seule fois a l'initialisation. Le
lanceur 1D cree et met en cache automatiquement chaque kernel nomme au
premier appel ; tous sont liberes a l'arret, sans ajouter de code
d'initialisation/liberation par kernel. Il choisit jusqu'a 256 threads par
groupe et arrondit la grille vers le haut. Ce choix convient aux kernels
elementaires independants ; un kernel imposant une taille de bloc precise
ou une reduction doit choisir explicitement ses dimensions et verifier les
limites du GPU. Le lanceur bas niveau `gpu_launch_kernel` de `gpu_launch.c`
accepte les dimensions CUDA grille/bloc en 1D, 2D et 3D et gere
`cudaLaunchKernel` ou `clSetKernelArg` et `clEnqueueNDRangeKernel`.

Limites : ce n'est pas un traducteur CUDA C++ complet. Les templates,
les surcharges C++, les intrinsics warp/shuffle, les atomiques specifiques,
les textures, PTX et le parallelisme dynamique necessitent un portage
particulier. La memoire partagee dynamique necessite une adaptation
supplementaire du lanceur commun, qui accepte actuellement les arguments
ordinaires non NULL et lance CUDA sans allocation shared dynamique.
Une barriere doit etre atteinte par tous les work-items du groupe.
Les bibliotheques cuBLAS/cuFFT doivent etre remplacees separement.
Les operations complexes fournies constituent un sous-ensemble de cuComplex.
Le cache de kernels et la file de commandes de cet exemple sont prevus
pour un appelant hote mono-thread.

Validation de la couche de portage : compilation CUDA et OpenCL en FP32
et FP64 sur TITAN V ; quatre tests CTest reussis, 100003 complexes,
erreur maximale CPU/GPU = 0. Les deux tests OpenCL ont egalement ete
relances avec succes apres introduction du cache de kernels nommes.
La validation numerique porte sur l'addition ; les autres fonctions de
compatibilite, les reductions et les grilles 2D/3D ne sont pas encore
testees individuellement. Aucun test sur AMD ou Intel pour le moment.

## Wrappers communs et lanceur generique CUDA/OpenCL

Chaque wrapper est maintenant ecrit une seule fois dans kernel.cu, par exemple :

```c
GpuStatus scale_complex(ComplexGPUPtr a, Real factor, size_t n)
{
    const GpuCount count = (GpuCount)n;
    const GpuKernelArg args[] = {
        {sizeof(a.ptr), &a.ptr},
        {sizeof(factor), &factor},
        {sizeof(count), &count}
    };
    if (!n) return GPU_SUCCESS;
    if (!a.ptr) return GPU_INVALID_VALUE;
    return gpu_launch_1d(GPU_KERNEL(scale_complex_kernel), n, args, 3);
}
```

GPU_KERNEL designe le symbole CUDA ou son nom textuel OpenCL. Il n'y a pas
de table de symboles a enrichir pour chaque nouveau kernel. GpuCount vaut
size_t en CUDA et cl_ulong cote hote OpenCL. Le lanceur reste interne au
module de kernels, afin de garder la DLL CUDA autonome et gpu_utils.c
compile en C11 par MinGW, sans dependance inverse DLL -> executable.
Le meme gpu_launch.c est compile par NVCC dans la DLL ou par GCC en OpenCL.
Les tailles et adresses doivent correspondre exactement a la signature
device : CUDA lit les tailles d'argument depuis sa propre signature,
contrairement a OpenCL qui utilise les tailles fournies et controle le
nombre d'arguments. Les wrappers types preservent cette correspondance.
Les appels hote restent mono-thread et le lanceur 1D utilise 256 threads
CUDA ou jusqu'a 256 work-items OpenCL selon les limites du kernel.

Deux nouvelles operations servent d'exemples : substract_complex (4 arguments)
et scale_complex (3 arguments, dont un scalaire Real). La soustraction
ecrit un tableau distinct, la mise a l'echelle agit en place.

Validation 23/12/2026 : Windows, NVIDIA TITAN V, CUDA 11.8, MSVC 2019,
GCC MinGW 11.2. Les quatre builds CMake CUDA FP32/FP64 et OpenCL
FP32/FP64 (dont les deux DLL reconstruites par build_cuda.bat) ont
reussi. CTest PASS dans les quatre configurations, sur 100003 elements
par operation :

| Backend | Precision | Addition | Soustraction | Mise a l'echelle |
|---|---|---:|---:|---:|
| CUDA | FP32 | 0 | 0 | 0 |
| CUDA | FP64 | 0 | 0 | 0 |
| OpenCL | FP32 | 0 | 0 | 0 |
| OpenCL | FP64 | 0 | 0 | 0 |

Valeurs : erreurs absolues maximales contre la reference CPU en precision
correspondante. Le test appelle deux fois add_complex pour exercer le
cache OpenCL, puis soustrait et multiplie le resultat par -2. L'avertissement
historique de redefinition de __cdecl dans le SDK CUDA reste sans effet.
Les grilles 2D/3D et les GPU AMD/Intel ne sont pas encore testes.

## FFT GPU avec VkFFT

`gpu_utils.h` expose maintenant l'interface C commune :

```c
GpuStatus gpu_fft(ComplexGPUPtr data, size_t n, int inverse);
```

La transformation est en place sur un tableau complexe de taille `n` :
`inverse=0` effectue la FFT directe et `inverse=1` la FFT inverse. Le plan
VkFFT est construit au premier appel puis reutilise pour le meme buffer et la
meme taille. La configuration active la normalisation de l'inverse
(`normalize=1`). CUDA utilise le backend CUDA de VkFFT ; OpenCL utilise son
backend OpenCL et la file OpenCL deja geree par `gpu_utils.c`.

Le depot VkFFT est fourni dans `third_party/VkFFT`. Il est header-only a la
compilation du projet, mais le backend CUDA utilise `nvrtc` et `cuda`, deja
lies par `build_cuda.bat`. Le premier appel FFT peut donc compiler le kernel
VkFFT a l'execution. `gpu_shutdown()` detruit le plan apres la synchronisation
de la file GPU.

Le test de `main.c` alloue un buffer FFT distinct de 1024 complexes et verifie
le retour FFT directe puis inverse contre les donnees CPU :

| Backend | Precision | Erreur du aller-retour | Resultat |
|---|---|---:|---|
| CUDA | FP32 | 1.68e-4 | PASS |
| CUDA | FP64 | 1.42e-13 | PASS |
| OpenCL | FP32 | 1.68e-4 | PASS |
| OpenCL | FP64 | 9.59e-14 | PASS |

L'erreur FP32 est comparee a une tolerance de `1e-3`, adaptee a une FFT
complexe en simple precision ; les operations addition/soustraction/echelle
restent testees avec leur tolerance stricte. L'interface est volontairement
limitee aux FFT complexes 1D en place ; les transforms 2D/3D, R2C/C2R et les
batches demanderont d'etendre les parametres du wrapper.

## Produits scalaires complexes avec cuBLAS et CLBlast

`gpu_dot_complex(a, b, n, conjugate_b, &result)` dans `gpu_utils.h`
calcule un produit scalaire de deux vecteurs contigus sur le GPU et rend
le scalaire sur le CPU. Passer 0 pour la somme de `a[i] * b[i]` et 1 pour
la somme de `a[i] * conj(b[i])`. Les routines BLAS `dotc` conjuguent le
premier argument, donc le wrapper leur passe `b` puis `a`. La precision
FP32 ou FP64 suit `COMPLEX_PRECISION`. Un vecteur vide donne zero.

CUDA lie la bibliotheque cuBLAS du Toolkit. Sous Windows, le dossier
`bin` du Toolkit CUDA choisi doit etre dans le PATH pour executer le test
CUDA et charger cuBLAS et NVRTC. OpenCL utilise CLBlast par
son API C. Pour reconstruire l'installation locale de CLBlast 1.6.3 sur
Windows, executer depuis la racine du projet dans PowerShell avec le SDK
OpenCL et Visual Studio 2022 x64 disponibles :

```powershell
git clone --depth 1 --branch 1.6.3 https://github.com/CNugteren/CLBlast.git cmake/ocl/build_clblast/source
$prefix = Join-Path (Get-Location) 'cmake/ocl/build_clblast/install'
cmake -S cmake/ocl/build_clblast/source -B cmake/ocl/build_clblast/compile -G 'Visual Studio 17 2022' -A x64 '-DCMAKE_POLICY_VERSION_MINIMUM=3.5' -DBUILD_SHARED_LIBS=ON -DSAMPLES=OFF -DTESTS=OFF -DTUNERS=OFF -DCLIENTS=OFF "-DCMAKE_INSTALL_PREFIX=$prefix"
cmake --build cmake/ocl/build_clblast/compile --config Release --parallel
cmake --install cmake/ocl/build_clblast/compile --config Release
```

Le projet OpenCL detecte ce prefixe automatiquement. Pour une installation
ailleurs, passer `-DCLBLAST_ROOT=...` a CMake. Sous Windows, CMake copie
la DLL de CLBlast au cote de l'executable. Le test existant compare les
deux variantes a des sommes CPU en double sur 100003 complexes.

Validation sur NVIDIA TITAN V sous Windows : CTest reussi pour CUDA et
OpenCL en FP32 et FP64. L'erreur maximale sur une composante, rapportee
a la somme des produits des normes L1 des paires complexes, est au plus
de 4,1e-8 en FP32 et 8,1e-14 en FP64 pour les deux variantes.
