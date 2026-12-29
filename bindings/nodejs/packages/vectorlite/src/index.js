const os = require('os');
const diskann = require('./diskann.js');

const supportedPlatformsAndArchs = {
    'darwin-arm64': '@1yefuwang1/vectorlite-darwin-arm64',
    'linux-x64': '@1yefuwang1/vectorlite-linux-x64',
    'linux-arm64': '@1yefuwang1/vectorlite-linux-arm64',
    'win32-x64': '@1yefuwang1/vectorlite-win32-x64',
};

const platformAndArch = `${os.platform()}-${os.arch()}`;

let vectorlitePathCache = undefined;

// Returns path to the vectorlite shared library
function vectorlitePath() {
    if (vectorlitePathCache) {
        return vectorlitePathCache;
    }
    const packageName = supportedPlatformsAndArchs[platformAndArch];
    if (!packageName) {
        throw new Error(`Platform ${platformAndArch} is not supported`);
    }
    const package = require(packageName);
    vectorlitePathCache = package.vectorlitePath();
    return vectorlitePathCache;
}

exports.vectorlitePath = vectorlitePath;
exports.BUILD_BUDGET = diskann.BUILD_BUDGET;
exports.control = diskann.control;
exports.knnParamBind = diskann.knnParamBind;
exports.packVector = diskann.packVector;
exports.publish = diskann.publish;
exports.status = diskann.status;
exports.vector = diskann.packVector;
