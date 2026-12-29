const { DatabaseSync } = require('node:sqlite');
const vectorlite = require('../src/index.js');

function open(database) {
    const connection = new DatabaseSync(database, { allowExtension: true });
    try {
        connection.loadExtension(process.env.VECTORLITE_RUST_EXTENSION || vectorlite.vectorlitePath());
        return connection;
    } catch (error) {
        connection.close();
        throw error;
    }
}

module.exports = {
    BUILD_BUDGET: vectorlite.BUILD_BUDGET,
    control: vectorlite.control,
    knnParamBind: vectorlite.knnParamBind,
    open,
    packVector: vectorlite.packVector,
    publish: vectorlite.publish,
    status: vectorlite.status,
    vector: vectorlite.packVector,
};
