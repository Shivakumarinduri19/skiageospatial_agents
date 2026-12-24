def classFactory(iface):
    from .plugin import GeospatialAIAgentPlugin
    return GeospatialAIAgentPlugin(iface)
