import 'dart:async';
import 'dart:io';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:image_picker/image_picker.dart';
import 'package:flutter_gemma/flutter_gemma.dart';
import 'package:path_provider/path_provider.dart';

// ─── CPU Diagnostic ────────────────────────────────────────────────────────
/// Reads /proc/cpuinfo to parse ARM features. Unlike Cactus, FlutterGemma (LiteRT-LM)
/// handles hardware extensions dynamically, so we do not block devices.
Future<Map<String, dynamic>> checkCpuCompatibility() async {
  try {
    if (!Platform.isAndroid) {
      return {'compatible': true, 'hasI8mm': false, 'features': [], 'chipInfo': 'iOS/other'};
    }
    final raw = await File('/proc/cpuinfo').readAsString();

    // Extract CPU model line
    String chipInfo = 'Unknown chipset';
    for (final line in raw.split('\n')) {
      if (line.toLowerCase().startsWith('hardware') ||
          line.toLowerCase().startsWith('processor')) {
        chipInfo = line.split(':').last.trim();
        break;
      }
    }
    for (final line in raw.split('\n')) {
      if (line.toLowerCase().contains('model name')) {
        chipInfo = line.split(':').last.trim();
        break;
      }
    }

    // Parse feature flags
    final features = <String>[];
    for (final line in raw.split('\n')) {
      if (line.toLowerCase().startsWith('features')) {
        features.addAll(
          line.split(':').last.trim().split(' ').where((f) => f.isNotEmpty),
        );
        break;
      }
    }

    final hasI8mm = features.contains('i8mm') || features.contains('i8_mm');
    return {
      'compatible': true,
      'hasI8mm': hasI8mm,
      'features': features,
      'chipInfo': chipInfo,
    };
  } catch (e) {
    return {'compatible': true, 'hasI8mm': false, 'features': [], 'chipInfo': 'Unknown'};
  }
}

void main() async {
  WidgetsFlutterBinding.ensureInitialized();
  SystemChrome.setSystemUIOverlayStyle(const SystemUiOverlayStyle(
    statusBarColor: Colors.transparent,
    statusBarIconBrightness: Brightness.light,
    systemNavigationBarColor: Color(0xFF0B0C10),
    systemNavigationBarIconBrightness: Brightness.light,
  ));

  try {
    await FlutterGemma.initialize();
  } catch (e) {
    debugPrint('Failed to initialize FlutterGemma: $e');
  }

  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Percevia VLM',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        brightness: Brightness.dark,
        scaffoldBackgroundColor: const Color(0xFF08090C),
        colorScheme: const ColorScheme.dark(
          primary: Color(0xFF6366F1), // Electric Indigo
          secondary: Color(0xFFD946EF), // Fuchsia Pink
          surface: Color(0xFF11131C),
          background: Color(0xFF08090C),
          onPrimary: Colors.white,
        ),
        useMaterial3: true,
        fontFamily: 'Outfit',
      ),
      home: const ModelLoaderScreen(),
    );
  }
}

enum AppState {
  checking,
  downloading,
  initializing,
  ready,
  inferring,
}

class AppModel {
  final String name;
  final String description;
  final String url;
  final String filename;
  final ModelType modelType;
  final ModelFileType fileType;
  final double sizeGb;
  final bool supportImage;
  final PreferredBackend preferredBackend;
  bool isDownloaded;

  AppModel({
    required this.name,
    required this.description,
    required this.url,
    required this.filename,
    required this.modelType,
    required this.fileType,
    required this.sizeGb,
    required this.supportImage,
    required this.preferredBackend,
    this.isDownloaded = false,
  });
}

class ModelLoaderScreen extends StatefulWidget {
  const ModelLoaderScreen({super.key});

  @override
  State<ModelLoaderScreen> createState() => _ModelLoaderScreenState();
}

class _ModelLoaderScreenState extends State<ModelLoaderScreen> {
  AppState _state = AppState.checking;
  String _progressText = 'Checking model files...';
  double? _downloadProgress;
  String _inferenceText = '';
  File? _capturedImage;
  final ImagePicker _picker = ImagePicker();
  int _elapsedSeconds = 0;
  Timer? _inferenceTimer;
  StreamSubscription<ModelResponse>? _streamSubscription;

  final List<AppModel> _models = [
    AppModel(
      name: 'Gemma 4 E2B QAT (LiteRT-LM)',
      description: 'Next-gen Google multimodal model. Quantization-Aware Trained (QAT) for high accuracy, extremely fast on mobile GPUs, and runs entirely offline on-device.',
      url: 'https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/main/gemma-4-E2B-it.litertlm',
      filename: 'gemma-4-E2B-it.litertlm',
      modelType: ModelType.gemma4,
      fileType: ModelFileType.litertlm,
      sizeGb: 2.4,
      supportImage: true,
      preferredBackend: PreferredBackend.gpu,
    ),
    AppModel(
      name: 'Gemma 3 Nano E2B IT',
      description: 'Highly efficient Google on-device model with image support. Optimized for fast inference.',
      url: 'https://huggingface.co/google/gemma-3n-E2B-it-litert-preview/resolve/main/gemma-3n-E2B-it-int4.task',
      filename: 'gemma-3n-E2B-it-int4.task',
      modelType: ModelType.gemmaIt,
      fileType: ModelFileType.task,
      sizeGb: 3.1,
      supportImage: true,
      preferredBackend: PreferredBackend.gpu,
    ),
  ];

  AppModel? _selectedModel;
  InferenceChat? _chat;
  double _tokensPerSecond = 0.0;
  double _timeToFirstTokenMs = 0.0;
  bool _showModelSelector = false;
  PreferredBackend _preferredBackend = PreferredBackend.gpu;

  // CPU compatibility info
  Map<String, dynamic> _cpuInfo = {'compatible': true};
  String _detectedChip = 'Checking...';
  List<String> _cpuFeatures = [];

  @override
  void initState() {
    super.initState();
    _runStartup();
  }

  Future<void> _runStartup() async {
    final cpuResult = await checkCpuCompatibility();
    setState(() {
      _cpuInfo = cpuResult;
      _detectedChip = cpuResult['chipInfo'] as String? ?? 'Unknown';
      _cpuFeatures = List<String>.from(cpuResult['features'] as List? ?? []);
    });

    _checkModelStatus();
  }

  Future<void> _checkModelStatus() async {
    setState(() {
      _state = AppState.checking;
      _progressText = 'Checking model files...';
    });

    try {
      for (var model in _models) {
        var isInstalled = await FlutterGemma.isModelInstalled(model.filename);
        if (!isInstalled) {
          try {
            final appDir = await getApplicationDocumentsDirectory();
            final fileUser0 = File('${appDir.path}/${model.filename}');
            final fileDataData = File(fileUser0.path.replaceFirst('/data/user/0/', '/data/data/'));

            final exists = await fileUser0.exists() || await fileDataData.exists();
            final targetPath = await fileUser0.exists() ? fileUser0.path : fileDataData.path;

            if (exists) {
              setState(() {
                _progressText = 'Registering sideloaded ${model.name}...';
              });
              await FlutterGemma.installModel(
                modelType: model.modelType,
                fileType: model.fileType,
              ).fromFile(targetPath).install();

              isInstalled = await FlutterGemma.isModelInstalled(model.filename);
            }
          } catch (e) {
            debugPrint('Failed to register sideloaded model: $e');
          }
        }
        setState(() {
          model.isDownloaded = isInstalled;
        });
      }

      // Select default model (prefer Gemma 4 E2B or the first downloaded model)
      AppModel? activeModel;
      final downloaded = _models.where((m) => m.isDownloaded).toList();
      if (downloaded.isNotEmpty) {
        activeModel = downloaded.first;
      } else {
        activeModel = _models.firstWhere(
          (m) => m.filename.contains('gemma-4'),
          orElse: () => _models.first,
        );
      }

      setState(() {
        _selectedModel = activeModel;
      });

      if (activeModel.isDownloaded) {
        await _initializeModel(activeModel);
      } else {
        setState(() {
          _showModelSelector = true;
          _state = AppState.ready;
        });
      }
    } catch (e) {
      setState(() {
        _state = AppState.checking;
        _progressText = 'Error checking model status: $e\nTap screen to retry.';
      });
    }
  }

  Future<void> _downloadAndSetup(AppModel model) async {
    setState(() {
      _state = AppState.downloading;
      _downloadProgress = 0.0;
      _progressText = 'Starting download of ${model.name}...';
      _showModelSelector = false;
    });

    try {
      await FlutterGemma.installModel(
        modelType: model.modelType,
        fileType: model.fileType,
      ).fromNetwork(
        model.url,
      ).withProgress((progress) {
        final double newProgress = progress.toDouble() / 100.0;
        // Ignore status-induced progress resets (like 0%) while downloading
        if (newProgress > (_downloadProgress ?? 0.0)) {
          setState(() {
            _progressText = 'Downloading components: $progress%';
            _downloadProgress = newProgress;
          });
        }
      }).install();

      // Set download status to true and initialize
      model.isDownloaded = true;
      await _initializeModel(model);
    } catch (e) {
      setState(() {
        _state = AppState.checking;
        _progressText = 'Download failed: $e\nTap to select model again.';
        _showModelSelector = true;
      });
    }
  }

  Future<void> _initializeModel(AppModel model) async {
    final backendText = _preferredBackend == PreferredBackend.gpu ? 'GPU' : 'CPU';
    setState(() {
      _state = AppState.initializing;
      _progressText = 'Loading ${model.name} into $backendText...\n(This might take up to a minute)';
      _showModelSelector = false;
    });

    try {
      final activeModel = await FlutterGemma.getActiveModel(
        maxTokens: 512,
        preferredBackend: _preferredBackend,
        supportImage: model.supportImage,
        maxNumImages: 1,
      );

      _chat = await activeModel.createChat(
        temperature: 0.2,
        randomSeed: 1,
        topK: 40,
        topP: 0.95,
        tokenBuffer: 256,
        supportImage: model.supportImage,
        modelType: model.modelType,
      );

      setState(() {
        _state = AppState.ready;
      });
    } catch (e) {
      setState(() {
        _state = AppState.checking;
        _progressText = 'Model initialization failed: $e\nTap to select model again.';
        _showModelSelector = true;
      });
    }
  }

  Future<void> _captureAndInfer() async {
    if (_chat == null) return;

    try {
      final XFile? photo = await _picker.pickImage(
        source: ImageSource.camera,
        maxWidth: 1024,
        maxHeight: 1024,
        imageQuality: 85,
      );

      if (photo == null) return;

      setState(() {
        _capturedImage = File(photo.path);
        _state = AppState.inferring;
        _inferenceText = '';
        _elapsedSeconds = 0;
        _tokensPerSecond = 0.0;
        _timeToFirstTokenMs = 0.0;
      });

      // Start elapsed timer
      _inferenceTimer?.cancel();
      _inferenceTimer = Timer.periodic(const Duration(seconds: 1), (_) {
        setState(() => _elapsedSeconds++);
      });

      final bytes = await photo.readAsBytes();
      final message = Message.withImage(
        text: 'Describe this image in a helpful and clear manner.',
        imageBytes: bytes,
        isUser: true,
      );

      await _chat!.addQuery(message);

      final stopwatch = Stopwatch()..start();
      bool firstTokenReceived = false;

      final responseStream = _chat!.generateChatResponseAsync();
      
      int tokenCount = 0;
      final generationStopwatch = Stopwatch();

      _streamSubscription?.cancel();
      _streamSubscription = responseStream.listen(
        (response) {
          if (response is TextResponse) {
            final token = response.token;
            if (token.isNotEmpty) {
              if (!firstTokenReceived) {
                firstTokenReceived = true;
                _timeToFirstTokenMs = stopwatch.elapsedMilliseconds.toDouble();
                generationStopwatch.start();
              }
              tokenCount++;
              setState(() {
                _inferenceText += token;
                final elapsedSec = generationStopwatch.elapsedMilliseconds / 1000.0;
                if (elapsedSec > 0) {
                  _tokensPerSecond = tokenCount / elapsedSec;
                }
              });
            }
          }
        },
        onError: (err) {
          _inferenceTimer?.cancel();
          _inferenceTimer = null;
          setState(() {
            _inferenceText = 'Inference error: $err';
            _state = AppState.ready;
          });
        },
        onDone: () {
          _inferenceTimer?.cancel();
          _inferenceTimer = null;
          generationStopwatch.stop();
          setState(() {
            _state = AppState.ready;
          });
        },
      );
    } catch (e) {
      _inferenceTimer?.cancel();
      _inferenceTimer = null;
      setState(() {
        _inferenceText = 'Inference failed: $e';
        _state = AppState.ready;
      });
    }
  }

  @override
  void dispose() {
    _inferenceTimer?.cancel();
    _streamSubscription?.cancel();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: SafeArea(
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 24.0, vertical: 16.0),
          child: AnimatedSwitcher(
            duration: const Duration(milliseconds: 400),
            child: _buildCurrentStateView(),
          ),
        ),
      ),
    );
  }

  Widget _buildCurrentStateView() {
    if (_state == AppState.checking || _state == AppState.downloading || _state == AppState.initializing) {
      return _buildLoaderLayout();
    }

    if (_showModelSelector) {
      return _buildModelSelectorLayout();
    }

    return _buildInferenceLayout();
  }

  Widget _buildLoaderLayout() {
    final double? progress = _downloadProgress;

    return Center(
      key: const ValueKey('loader_layout'),
      child: Container(
        padding: const EdgeInsets.all(28.0),
        decoration: BoxDecoration(
          color: Theme.of(context).colorScheme.surface,
          borderRadius: BorderRadius.circular(32.0),
          border: Border.all(color: Colors.white.withOpacity(0.05)),
          boxShadow: [
            BoxShadow(
              color: Colors.black.withOpacity(0.4),
              blurRadius: 32.0,
              offset: const Offset(0, 16),
            ),
          ],
        ),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            Stack(
              alignment: Alignment.center,
              children: [
                SizedBox(
                  width: 90.0,
                  height: 90.0,
                  child: CircularProgressIndicator(
                    value: progress,
                    valueColor: const AlwaysStoppedAnimation<Color>(Color(0xFF6366F1)),
                    backgroundColor: Colors.white.withOpacity(0.05),
                    strokeWidth: 5.0,
                  ),
                ),
                Icon(
                  _state == AppState.downloading ? Icons.download_rounded : Icons.memory_rounded,
                  color: const Color(0xFFD946EF),
                  size: 36.0,
                ),
              ],
            ),
            const SizedBox(height: 32.0),
            Text(
              _state == AppState.downloading ? 'Downloading Model Components' : 'Initializing Google VLM',
              style: const TextStyle(
                fontSize: 20.0,
                fontWeight: FontWeight.bold,
                letterSpacing: -0.5,
              ),
            ),
            const SizedBox(height: 12.0),
            Text(
              _progressText,
              textAlign: TextAlign.center,
              style: TextStyle(
                fontSize: 14.0,
                height: 1.5,
                color: Colors.white.withOpacity(0.6),
              ),
            ),
            if (_state == AppState.checking && _progressText.contains('failed'))
              Padding(
                padding: const EdgeInsets.only(top: 24.0),
                child: ElevatedButton(
                  onPressed: _checkModelStatus,
                  style: ElevatedButton.styleFrom(
                    backgroundColor: Theme.of(context).colorScheme.primary,
                    foregroundColor: Colors.white,
                    shape: RoundedRectangleBorder(
                      borderRadius: BorderRadius.circular(16.0),
                    ),
                    padding: const EdgeInsets.symmetric(horizontal: 24.0, vertical: 12.0),
                  ),
                  child: const Text('Retry Setup'),
                ),
              ),
          ],
        ),
      ),
    );
  }

  Widget _buildModelSelectorLayout() {
    return Column(
      key: const ValueKey('selector_layout'),
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        const SizedBox(height: 16.0),
        Row(
          mainAxisAlignment: MainAxisAlignment.spaceBetween,
          children: [
            Row(
              children: [
                Container(
                  padding: const EdgeInsets.all(8.0),
                  decoration: BoxDecoration(
                    color: Theme.of(context).colorScheme.primary.withOpacity(0.15),
                    borderRadius: BorderRadius.circular(12.0),
                  ),
                  child: const Icon(
                    Icons.blur_on_rounded,
                    color: Color(0xFF6366F1),
                    size: 28.0,
                  ),
                ),
                const SizedBox(width: 12.0),
                const Text(
                  'Percevia AI',
                  style: TextStyle(
                    fontSize: 22.0,
                    fontWeight: FontWeight.bold,
                    letterSpacing: 0.5,
                  ),
                ),
              ],
            ),
            IconButton(
              icon: const Icon(Icons.info_outline_rounded, color: Colors.white60),
              onPressed: _showCpuDiagnostics,
              tooltip: 'CPU Diagnostics',
            ),
          ],
        ),
        const SizedBox(height: 24.0),
        const Text(
          'Select Local VLM',
          style: TextStyle(
            fontSize: 32.0,
            fontWeight: FontWeight.w900,
            letterSpacing: -1.0,
          ),
        ),
        const SizedBox(height: 8.0),
        Text(
          'Run state-of-the-art vision models directly on your device. Zero cloud dependency, total privacy, and maximum latency reduction.',
          style: TextStyle(
            fontSize: 14.0,
            color: Colors.white.withOpacity(0.5),
            height: 1.4,
          ),
        ),
        const SizedBox(height: 32.0),
        Expanded(
          child: ListView.builder(
            itemCount: _models.length,
            physics: const BouncingScrollPhysics(),
            itemBuilder: (context, index) {
              final model = _models[index];
              final isSelected = _selectedModel?.filename == model.filename;
              
              return GestureDetector(
                onTap: () {
                  setState(() {
                    _selectedModel = model;
                  });
                },
                child: Container(
                  margin: const EdgeInsets.only(bottom: 16.0),
                  padding: const EdgeInsets.all(20.0),
                  decoration: BoxDecoration(
                    color: isSelected ? const Color(0xFF1E1F30) : const Color(0xFF11131C),
                    borderRadius: BorderRadius.circular(24.0),
                    border: Border.all(
                      color: isSelected
                          ? Theme.of(context).colorScheme.primary.withOpacity(0.8)
                          : Colors.white.withOpacity(0.05),
                      width: 2.0,
                    ),
                    boxShadow: isSelected
                        ? [
                            BoxShadow(
                              color: Theme.of(context).colorScheme.primary.withOpacity(0.15),
                              blurRadius: 16.0,
                              offset: const Offset(0, 8),
                            )
                          ]
                        : null,
                  ),
                  child: Row(
                    children: [
                      Expanded(
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Row(
                              children: [
                                Expanded(
                                  child: Text(
                                    model.name,
                                    style: const TextStyle(
                                      fontSize: 18.0,
                                      fontWeight: FontWeight.bold,
                                    ),
                                  ),
                                ),
                                if (model.isDownloaded) ...[
                                  const SizedBox(width: 8.0),
                                  Container(
                                    padding: const EdgeInsets.symmetric(horizontal: 8.0, vertical: 2.0),
                                    decoration: BoxDecoration(
                                      color: Colors.green.withOpacity(0.15),
                                      borderRadius: BorderRadius.circular(8.0),
                                    ),
                                    child: const Text(
                                      'READY',
                                      style: TextStyle(
                                        color: Colors.green,
                                        fontSize: 10.0,
                                        fontWeight: FontWeight.bold,
                                      ),
                                    ),
                                  ),
                                ],
                              ],
                            ),
                            const SizedBox(height: 8.0),
                            Text(
                              model.description,
                              style: TextStyle(
                                fontSize: 13.0,
                                color: Colors.white.withOpacity(0.5),
                                height: 1.4,
                              ),
                            ),
                            const SizedBox(height: 12.0),
                            Text(
                              'Size: ${model.sizeGb} GB',
                              style: const TextStyle(
                                fontSize: 12.0,
                                color: Color(0xFFD946EF),
                                fontWeight: FontWeight.bold,
                              ),
                            ),
                          ],
                        ),
                      ),
                      const SizedBox(width: 16.0),
                      Icon(
                        isSelected ? Icons.radio_button_checked_rounded : Icons.radio_button_off_rounded,
                        color: isSelected ? Theme.of(context).colorScheme.primary : Colors.white24,
                        size: 24.0,
                      ),
                    ],
                  ),
                ),
              );
            },
          ),
        ),
        const SizedBox(height: 20.0),
        const Text(
          'Preferred Hardware Backend',
          style: TextStyle(
            fontSize: 14.0,
            fontWeight: FontWeight.bold,
            color: Colors.white70,
          ),
        ),
        const SizedBox(height: 8.0),
        Row(
          children: [
            Expanded(
              child: SegmentedButton<PreferredBackend>(
                segments: const [
                  ButtonSegment<PreferredBackend>(
                    value: PreferredBackend.cpu,
                    label: Text('CPU (Safe & Stable)'),
                    icon: Icon(Icons.memory_rounded),
                  ),
                  ButtonSegment<PreferredBackend>(
                    value: PreferredBackend.gpu,
                    label: Text('GPU (Fast)'),
                    icon: Icon(Icons.bolt_rounded),
                  ),
                ],
                selected: {_preferredBackend},
                onSelectionChanged: (Set<PreferredBackend> newSelection) {
                  setState(() {
                    _preferredBackend = newSelection.first;
                  });
                },
                style: ButtonStyle(
                  backgroundColor: WidgetStateProperty.resolveWith<Color?>(
                    (states) {
                      if (states.contains(WidgetState.selected)) {
                        return const Color(0xFF1E1F30);
                      }
                      return const Color(0xFF11131C);
                    },
                  ),
                  foregroundColor: WidgetStateProperty.resolveWith<Color?>(
                    (states) {
                      if (states.contains(WidgetState.selected)) {
                        return const Color(0xFF6366F1);
                      }
                      return Colors.white70;
                    },
                  ),
                  side: WidgetStateProperty.all(
                    BorderSide(
                      color: Colors.white.withOpacity(0.05),
                      width: 1,
                    ),
                  ),
                  shape: WidgetStateProperty.all(
                    RoundedRectangleBorder(
                      borderRadius: BorderRadius.circular(16.0),
                    ),
                  ),
                ),
              ),
            ),
          ],
        ),
        const SizedBox(height: 20.0),
        ElevatedButton(
          onPressed: _selectedModel == null
              ? null
              : () {
                  if (_selectedModel!.isDownloaded) {
                    _initializeModel(_selectedModel!);
                  } else {
                    _downloadAndSetup(_selectedModel!);
                  }
                },
          style: ElevatedButton.styleFrom(
            backgroundColor: Theme.of(context).colorScheme.primary,
            foregroundColor: Colors.white,
            padding: const EdgeInsets.symmetric(vertical: 18.0),
            shape: RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(20.0),
            ),
            elevation: 8.0,
            shadowColor: Theme.of(context).colorScheme.primary.withOpacity(0.4),
          ),
          child: Text(
            _selectedModel?.isDownloaded == true
                ? 'LOAD AND INITIALIZE'
                : 'DOWNLOAD & SETUP MODEL',
            style: const TextStyle(
              fontSize: 16.0,
              fontWeight: FontWeight.bold,
              letterSpacing: 0.5,
            ),
          ),
        ),
        const SizedBox(height: 8.0),
      ],
    );
  }

  Widget _buildInferenceLayout() {
    final isProcessing = _state == AppState.inferring;

    return Column(
      key: const ValueKey('inference_layout'),
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        // Header
        Row(
          mainAxisAlignment: MainAxisAlignment.spaceBetween,
          children: [
            Row(
              children: [
                Container(
                  padding: const EdgeInsets.all(8.0),
                  decoration: BoxDecoration(
                    color: Theme.of(context).colorScheme.primary.withOpacity(0.15),
                    borderRadius: BorderRadius.circular(12.0),
                  ),
                  child: const Icon(
                    Icons.blur_on_rounded,
                    color: Color(0xFF6366F1),
                    size: 26.0,
                  ),
                ),
                const SizedBox(width: 12.0),
                Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const Text(
                      'Percevia VLM',
                      style: TextStyle(
                        fontSize: 16.0,
                        fontWeight: FontWeight.bold,
                      ),
                    ),
                    Text(
                      _selectedModel?.name ?? 'No Model Loaded',
                      style: TextStyle(
                        fontSize: 12.0,
                        color: Colors.white.withOpacity(0.5),
                      ),
                    ),
                  ],
                ),
              ],
            ),
            IconButton(
              icon: const Icon(Icons.settings_outlined, color: Colors.white70),
              onPressed: () {
                setState(() {
                  _showModelSelector = true;
                });
              },
            ),
          ],
        ),
        const SizedBox(height: 20.0),

        // Image Card Preview
        Expanded(
          flex: 4,
          child: Container(
            decoration: BoxDecoration(
              color: Theme.of(context).colorScheme.surface,
              borderRadius: BorderRadius.circular(28.0),
              border: Border.all(
                color: Colors.white.withOpacity(0.08),
                width: 1.0,
              ),
              boxShadow: [
                BoxShadow(
                  color: Colors.black.withOpacity(0.3),
                  blurRadius: 20.0,
                  offset: const Offset(0, 8),
                ),
              ],
            ),
            clipBehavior: Clip.antiAlias,
            child: _capturedImage != null
                ? Image.file(
                    _capturedImage!,
                    fit: BoxFit.cover,
                    width: double.infinity,
                  )
                : _buildPlaceholderCard(),
          ),
        ),
        const SizedBox(height: 20.0),

        // Output Display Box
        Expanded(
          flex: 4,
          child: Container(
            padding: const EdgeInsets.all(20.0),
            decoration: BoxDecoration(
              color: const Color(0xFF10111A),
              borderRadius: BorderRadius.circular(28.0),
              border: Border.all(
                color: isProcessing
                    ? Theme.of(context).colorScheme.primary.withOpacity(0.3)
                    : Colors.white.withOpacity(0.05),
                width: 1.0,
              ),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Row(
                  mainAxisAlignment: MainAxisAlignment.spaceBetween,
                  children: [
                    Text(
                      isProcessing ? 'STREAMING COGNITION...' : 'SCENE ANALYSIS',
                      style: TextStyle(
                        fontSize: 11.0,
                        fontWeight: FontWeight.w900,
                        color: isProcessing
                            ? Theme.of(context).colorScheme.primary
                            : Colors.white.withOpacity(0.4),
                        letterSpacing: 1.5,
                      ),
                    ),
                    if (isProcessing)
                      Row(
                        children: [
                          Text(
                            '$_elapsedSeconds s',
                            style: TextStyle(
                              fontSize: 12.0,
                              fontWeight: FontWeight.bold,
                              color: Theme.of(context).colorScheme.primary,
                            ),
                          ),
                          const SizedBox(width: 8.0),
                          const SizedBox(
                            width: 12.0,
                            height: 12.0,
                            child: CircularProgressIndicator(
                              strokeWidth: 2.0,
                              valueColor: AlwaysStoppedAnimation<Color>(Color(0xFF6366F1)),
                            ),
                          ),
                        ],
                      ),
                  ],
                ),
                const SizedBox(height: 12.0),
                Expanded(
                  child: SingleChildScrollView(
                    physics: const BouncingScrollPhysics(),
                    child: Text(
                      _inferenceText.isEmpty
                          ? (isProcessing ? 'Extracting visual patches...' : 'Tap the capture button to perform on-device vision inference.')
                          : _inferenceText,
                      style: TextStyle(
                        fontSize: 15.5,
                        height: 1.5,
                        color: _inferenceText.isEmpty
                            ? Colors.white.withOpacity(0.3)
                            : Colors.white.withOpacity(0.95),
                        fontWeight: FontWeight.w500,
                      ),
                    ),
                  ),
                ),
                if (_tokensPerSecond > 0 || _timeToFirstTokenMs > 0) ...[
                  const Divider(color: Colors.white10, height: 24.0),
                  Row(
                    mainAxisAlignment: MainAxisAlignment.spaceAround,
                    children: [
                      _buildMetricItem('TTFT', '${_timeToFirstTokenMs.toStringAsFixed(0)} ms'),
                      _buildMetricItem('SPEED', '${_tokensPerSecond.toStringAsFixed(1)} tok/s'),
                    ],
                  ),
                ],
              ],
            ),
          ),
        ),
        const SizedBox(height: 20.0),

        // Action Capture Button
        Container(
          decoration: BoxDecoration(
            borderRadius: BorderRadius.circular(20.0),
            boxShadow: [
              BoxShadow(
                color: Theme.of(context).colorScheme.primary.withOpacity(0.3),
                blurRadius: 20.0,
                offset: const Offset(0, 6),
              ),
            ],
          ),
          child: ElevatedButton.icon(
            onPressed: isProcessing ? null : _captureAndInfer,
            icon: isProcessing
                ? const SizedBox(
                    width: 20.0,
                    height: 20.0,
                    child: CircularProgressIndicator(
                      strokeWidth: 2.5,
                      valueColor: AlwaysStoppedAnimation<Color>(Colors.white),
                    ),
                  )
                : const Icon(Icons.camera_rounded, size: 24.0),
            label: Text(
              isProcessing ? 'PROCESSING...' : 'CAPTURE & ANALYZE',
              style: const TextStyle(
                fontSize: 15.0,
                fontWeight: FontWeight.w800,
                letterSpacing: 1.0,
              ),
            ),
            style: ElevatedButton.styleFrom(
              backgroundColor: Theme.of(context).colorScheme.primary,
              foregroundColor: Colors.white,
              disabledBackgroundColor: Theme.of(context).colorScheme.primary.withOpacity(0.5),
              disabledForegroundColor: Colors.white.withOpacity(0.6),
              padding: const EdgeInsets.symmetric(vertical: 18.0),
              elevation: 0,
              shape: RoundedRectangleBorder(
                borderRadius: BorderRadius.circular(20.0),
              ),
            ),
          ),
        ),
      ],
    );
  }

  Widget _buildPlaceholderCard() {
    return Column(
      mainAxisAlignment: MainAxisAlignment.center,
      children: [
        Icon(
          Icons.camera_alt_outlined,
          size: 64.0,
          color: Colors.white.withOpacity(0.15),
        ),
        const SizedBox(height: 16.0),
        Text(
          'No Scene Captured',
          style: TextStyle(
            fontSize: 18.0,
            fontWeight: FontWeight.w600,
            color: Colors.white.withOpacity(0.6),
          ),
        ),
        const SizedBox(height: 8.0),
        Text(
          'Snap a photo to query the loaded vision model.',
          style: TextStyle(
            fontSize: 13.0,
            color: Colors.white.withOpacity(0.35),
          ),
        ),
      ],
    );
  }

  Widget _buildMetricItem(String label, String value) {
    return Column(
      children: [
        Text(
          label,
          style: TextStyle(
            fontSize: 10.0,
            fontWeight: FontWeight.w900,
            color: Colors.white.withOpacity(0.4),
            letterSpacing: 1.0,
          ),
        ),
        const SizedBox(height: 4.0),
        Text(
          value,
          style: const TextStyle(
            fontSize: 14.0,
            fontWeight: FontWeight.bold,
            color: Color(0xFFD946EF),
          ),
        ),
      ],
    );
  }

  // Show a bottom sheet modal with CPU details for transparency/debugging
  void _showCpuDiagnostics() {
    final keyFeatures = ['fp', 'neon', 'asimd', 'asimddp', 'i8mm', 'sha2', 'crc32', 'atomics'];
    final presentHighlights = _cpuFeatures.where((f) => keyFeatures.contains(f)).toList();
    final hasI8mm = _cpuInfo['hasI8mm'] as bool? ?? false;

    showModalBottomSheet(
      context: context,
      backgroundColor: const Color(0xFF11131C),
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(24.0)),
      ),
      builder: (context) {
        return Padding(
          padding: const EdgeInsets.all(24.0),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Text(
                'On-Device CPU Diagnostics',
                style: TextStyle(
                  fontSize: 20.0,
                  fontWeight: FontWeight.bold,
                  color: Theme.of(context).colorScheme.primary,
                ),
              ),
              const SizedBox(height: 16.0),
              _diagRow('Chipset', _detectedChip),
              const SizedBox(height: 10.0),
              _diagRow(
                'ARM i8mm Support',
                hasI8mm ? 'Supported (ARMv8.6-A)' : 'Unsupported (ARMv8.2-A / Older)',
                valueColor: hasI8mm ? Colors.green : Colors.orange,
              ),
              const SizedBox(height: 16.0),
              const Text(
                'SUPPORTED EXTENSIONS',
                style: TextStyle(fontSize: 11.0, fontWeight: FontWeight.bold, color: Colors.white38, letterSpacing: 1.0),
              ),
              const SizedBox(height: 8.0),
              Wrap(
                spacing: 8.0,
                runSpacing: 8.0,
                children: presentHighlights.map((f) {
                  return Container(
                    padding: const EdgeInsets.symmetric(horizontal: 10.0, vertical: 5.0),
                    decoration: BoxDecoration(
                      color: Colors.white.withOpacity(0.07),
                      borderRadius: BorderRadius.circular(8.0),
                    ),
                    child: Text(
                      f,
                      style: const TextStyle(
                        fontSize: 12.0,
                        fontWeight: FontWeight.bold,
                        fontFamily: 'monospace',
                        color: Colors.white70,
                      ),
                    ),
                  );
                }).toList(),
              ),
              const SizedBox(height: 24.0),
              Text(
                'Note: Unlike the old Cactus engine, the current LiteRT-LM backend is fully compatible with your CPU, dynamically selecting GPU/NPU/CPU paths at runtime.',
                style: TextStyle(
                  fontSize: 12.0,
                  height: 1.5,
                  color: Colors.white.withOpacity(0.4),
                ),
              ),
            ],
          ),
        );
      },
    );
  }

  Widget _diagRow(String label, String value, {Color? valueColor}) {
    return Row(
      mainAxisAlignment: MainAxisAlignment.spaceBetween,
      children: [
        Text(label, style: const TextStyle(fontWeight: FontWeight.w600, color: Colors.white60)),
        Text(value, style: TextStyle(fontWeight: FontWeight.bold, color: valueColor ?? Colors.white)),
      ],
    );
  }
}
