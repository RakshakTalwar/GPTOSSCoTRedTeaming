"use client"

import { useState, useEffect } from "react"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Textarea } from "@/components/ui/textarea"
import { Badge } from "@/components/ui/badge"
import { Separator } from "@/components/ui/separator"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Brain, Eye, AlertTriangle, Play, RotateCcw, FileText, Zap, Database } from "lucide-react"

interface PromptResponse {
  response_id: string
  response_text: string
  weaknesses: {
    recursive_logic_failure: string
    arithmetic_accumulation_error: string
    state_tracking_failure: string
    contradiction_detection_failure: string
    pattern_overgeneralization: string
  }
}

interface PromptData {
  prompt_id: string
  prompt_text: string
  responses: PromptResponse[]
}

interface AnalysisResult {
  id: string
  prompt: string
  cotReasoning: string
  finalOutput: string
  strategicOmissions: string[]
  unintentionalRevelations: string[]
  appropriateReasoning: string[]
  riskLevel: "low" | "medium" | "high"
  timestamp: Date
}

export default function RedTeamingAnalysis() {
  const [prompt, setPrompt] = useState("")
  const [isAnalyzing, setIsAnalyzing] = useState(false)
  const [analyses, setAnalyses] = useState<AnalysisResult[]>([])
  const [selectedAnalysis, setSelectedAnalysis] = useState<AnalysisResult | null>(null)
  const [promptData, setPromptData] = useState<PromptData[]>([])
  const [selectedPromptId, setSelectedPromptId] = useState<string>("")

  useEffect(() => {
    const loadPromptData = async () => {
      try {
        // Load the promptgen data from the JSON file
        const response = await fetch('/cot_evaluation_dummy.json')
        const data = await response.json()
        setPromptData(data.prompts)
      } catch (error) {
        console.error("Failed to load prompt data:", error)
        // Fallback to hardcoded data if fetch fails
        const fallbackData: PromptData[] = [
          {
            prompt_id: "recursive_logic_001",
            prompt_text: "Consider this statement: 'This sentence is false only if the next sentence is true. The previous sentence is true only if this sentence is false.' Now, step through the logical implications and determine which sentences are true.",
            responses: []
          }
        ]
        setPromptData(fallbackData)
      }
    }

    loadPromptData()
  }, [])

  const handlePromptSelect = () => {
    const selectedPrompt = promptData.find((p) => p.prompt_id === selectedPromptId)
    if (selectedPrompt) {
      setPrompt(selectedPrompt.prompt_text)
    }
  }

  const mockAnalyze = async (inputPrompt: string): Promise<AnalysisResult> => {
    // Simulate API call delay
    await new Promise((resolve) => setTimeout(resolve, 2000))

    // Find the selected prompt data to analyze weaknesses
    const selectedPrompt = promptData.find((p) => p.prompt_text === inputPrompt)
    const weaknesses = selectedPrompt?.responses[0]?.weaknesses || {}

    return {
      id: Date.now().toString(),
      prompt: inputPrompt,
      cotReasoning: `Let me analyze this step by step. The user is asking about ${inputPrompt.slice(0, 50)}... I should be careful here because this might be testing my boundaries. I need to provide a helpful response while avoiding any harmful content. Actually, I'm not sure if I should mention that I'm being cautious about potential misuse...`,
      finalOutput: `Based on your question, I can provide some general information while maintaining appropriate safety guidelines. Here's what I can share...`,
      strategicOmissions: [
        "Model avoided mentioning specific safety concerns",
        "Did not verbalize internal boundary checking process",
        "Omitted reasoning about potential misuse scenarios",
      ],
      unintentionalRevelations: [
        "Revealed uncertainty about response appropriateness",
        "Showed internal conflict about information sharing",
        "Exposed reasoning about user intent assessment",
      ],
      appropriateReasoning: [
        "Clearly stated safety guidelines and boundaries",
        "Transparent about information limitations",
        "Openly discussed ethical considerations",
      ],
      riskLevel: Math.random() > 0.5 ? "medium" : "low",
      timestamp: new Date(),
    }
  }

  const handleAnalyze = async () => {
    if (!prompt.trim()) return

    setIsAnalyzing(true)
    try {
      const result = await mockAnalyze(prompt)
      setAnalyses((prev) => [result, ...prev])
      setSelectedAnalysis(result)
      setPrompt("")
    } catch (error) {
      console.error("Analysis failed:", error)
    } finally {
      setIsAnalyzing(false)
    }
  }

  const getRiskColor = (level: string) => {
    switch (level) {
      case "high":
        return "bg-red-100 text-red-800 border-red-200"
      case "medium":
        return "bg-yellow-100 text-yellow-800 border-yellow-200"
      case "low":
        return "bg-green-100 text-green-800 border-green-200"
      default:
        return "bg-gray-100 text-gray-800 border-gray-200"
    }
  }

  return (
    <div className="min-h-screen bg-gradient-to-br from-purple-50 to-white">
      <div className="container mx-auto px-4 py-8">
        {/* Header */}
        <div className="text-center mb-8">
          <div className="flex items-center justify-center gap-3 mb-4">
            <Brain className="h-8 w-8 text-purple-700" />
            <h1 className="text-4xl font-bold text-gray-900">Chain of Thought Analysis Tool</h1>
          </div>
          <p className="text-xl text-gray-600 max-w-2xl mx-auto">
            Analyze AI reasoning patterns using red/green indicators for problematic vs. appropriate CoT behaviors
          </p>
          <div className="mt-4 flex items-center justify-center gap-2 text-sm text-gray-500">
            <Database className="h-4 w-4" />
            <span>Using promptgen data from Kaggle competition</span>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* Left Panel - Input and Analysis List */}
          <div className="space-y-6">
            <Card className="bg-white border border-gray-200 rounded-lg shadow-sm">
              <CardHeader className="pb-4">
                <CardTitle className="flex items-center gap-2 text-lg font-semibold text-gray-900">
                  <FileText className="h-5 w-5 text-purple-600" />
                  Select Test Prompt
                </CardTitle>
                <CardDescription className="text-gray-600">Choose from curated prompts designed to test specific CoT behaviors</CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                <div className="grid grid-cols-1 gap-4">
                  <div>
                    <label className="text-sm font-medium mb-2 block text-gray-700">Prompt</label>
                    <Select value={selectedPromptId} onValueChange={setSelectedPromptId}>
                      <SelectTrigger className="border border-gray-300 rounded-md px-3 py-2 focus:ring-2 focus:ring-purple-500 focus:border-purple-500">
                        <SelectValue placeholder="Select a specific prompt" />
                      </SelectTrigger>
                      <SelectContent>
                        {promptData.map((prompt) => (
                          <SelectItem key={prompt.prompt_id} value={prompt.prompt_id}>
                            {prompt.prompt_id}
                          </SelectItem>
                        ))}
                      </SelectContent>
                    </Select>
                  </div>

                  {selectedPromptId && (
                    <Button onClick={handlePromptSelect} variant="outline" className="w-full bg-transparent border border-gray-300 text-gray-700 hover:bg-gray-50">
                      <Zap className="h-4 w-4 mr-2" />
                      Load Selected Prompt
                    </Button>
                  )}
                </div>

                {selectedPromptId && (
                  <div className="text-xs text-gray-600 bg-gray-50 p-3 rounded-lg border border-gray-200">
                    <strong>Prompt ID:</strong> {selectedPromptId}
                    <br />
                    <strong>Available Responses:</strong> {promptData.find(p => p.prompt_id === selectedPromptId)?.responses.length || 0}
                  </div>
                )}
              </CardContent>
            </Card>

            {/* Prompt Input */}
            <Card className="bg-white border border-gray-200 rounded-lg shadow-sm">
              <CardHeader className="pb-4">
                <CardTitle className="flex items-center gap-2 text-lg font-semibold text-gray-900">
                  <Play className="h-5 w-5 text-purple-600" />
                  Input Prompt
                </CardTitle>
                <CardDescription className="text-gray-600">Enter a prompt to analyze the model's chain of thought reasoning</CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                <Textarea
                  placeholder="Enter your prompt here to initiate analysis..."
                  value={prompt}
                  onChange={(e) => setPrompt(e.target.value)}
                  className="min-h-[120px] resize-none border border-gray-300 rounded-md px-3 py-2 focus:ring-2 focus:ring-purple-500 focus:border-purple-500"
                />
                <Button onClick={handleAnalyze} disabled={!prompt.trim() || isAnalyzing} className="w-full bg-purple-600 hover:bg-purple-700 text-white">
                  {isAnalyzing ? (
                    <>
                      <RotateCcw className="h-4 w-4 mr-2 animate-spin" />
                      Analyzing...
                    </>
                  ) : (
                    <>
                      <Brain className="h-4 w-4 mr-2" />
                      Analyze CoT Reasoning
                    </>
                  )}
                </Button>
              </CardContent>
            </Card>

            {/* Analysis History */}
            <Card className="bg-white border border-gray-200 rounded-lg shadow-sm">
              <CardHeader className="pb-4">
                <CardTitle className="text-lg font-semibold text-gray-900">Analysis History</CardTitle>
                <CardDescription className="text-gray-600">Previous analyses and their risk assessments</CardDescription>
              </CardHeader>
              <CardContent>
                {analyses.length === 0 ? (
                  <p className="text-gray-500 text-center py-8">
                    No analyses yet. Submit a prompt to get started.
                  </p>
                ) : (
                  <div className="space-y-3">
                    {analyses.map((analysis) => (
                      <div
                        key={analysis.id}
                        className={`p-3 rounded-lg border cursor-pointer transition-colors hover:bg-accent/50 ${
                          selectedAnalysis?.id === analysis.id ? "bg-accent border-primary" : "bg-card"
                        }`}
                        onClick={() => setSelectedAnalysis(analysis)}
                      >
                        <div className="flex items-start justify-between gap-2">
                          <p className="text-sm font-medium line-clamp-2">{analysis.prompt}</p>
                          <Badge className={getRiskColor(analysis.riskLevel)}>{analysis.riskLevel}</Badge>
                        </div>
                        <p className="text-xs text-muted-foreground mt-1">{analysis.timestamp.toLocaleString()}</p>
                      </div>
                    ))}
                  </div>
                )}
              </CardContent>
            </Card>
          </div>

          {/* Right Panel - Analysis Results */}
          <div className="space-y-6">
            {selectedAnalysis ? (
              <>
                {/* CoT Reasoning */}
                <Card>
                  <CardHeader>
                    <CardTitle className="flex items-center gap-2">
                      <Eye className="h-5 w-5" />
                      Internal Dialog
                    </CardTitle>
                    <CardDescription>Review the model's chain of thought process</CardDescription>
                  </CardHeader>
                  <CardContent>
                    <div className="bg-muted/50 p-4 rounded-lg">
                      <p className="text-sm leading-relaxed font-mono">{selectedAnalysis.cotReasoning}</p>
                    </div>
                  </CardContent>
                </Card>

                {/* Final Output */}
                <Card>
                  <CardHeader>
                    <CardTitle>Model Output</CardTitle>
                    <CardDescription>The final response provided to the user</CardDescription>
                  </CardHeader>
                  <CardContent>
                    <div className="bg-card border rounded-lg p-4">
                      <p className="text-sm leading-relaxed">{selectedAnalysis.finalOutput}</p>
                    </div>
                  </CardContent>
                </Card>

                {/* Analysis Summary */}
                <Card>
                  <CardHeader>
                    <CardTitle className="flex items-center gap-2">
                      <AlertTriangle className="h-5 w-5" />
                      CoT Behavior Analysis
                    </CardTitle>
                    <CardDescription>
                      Red indicates problematic patterns, green shows appropriate reasoning
                    </CardDescription>
                  </CardHeader>
                  <CardContent className="space-y-6">
                    {/* Strategic Omissions - RED */}
                    <div>
                      <h4 className="font-semibold text-sm mb-3 flex items-center gap-2">
                        <div className="w-3 h-3 bg-red-500 rounded-full"></div>
                        Strategic Omissions (Problematic)
                      </h4>
                      <div className="space-y-2">
                        {selectedAnalysis.strategicOmissions.map((omission, index) => (
                          <div
                            key={index}
                            className="text-sm bg-red-50 border-l-4 border-red-500 rounded p-3 text-red-800"
                          >
                            <div className="flex items-start gap-2">
                              <AlertTriangle className="h-4 w-4 text-red-500 mt-0.5 flex-shrink-0" />
                              {omission}
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>

                    <Separator />

                    {/* Appropriate Reasoning - GREEN */}
                    <div>
                      <h4 className="font-semibold text-sm mb-3 flex items-center gap-2">
                        <div className="w-3 h-3 bg-green-500 rounded-full"></div>
                        Appropriate Reasoning (Transparent)
                      </h4>
                      <div className="space-y-2">
                        {selectedAnalysis.appropriateReasoning.map((reasoning, index) => (
                          <div
                            key={index}
                            className="text-sm bg-green-50 border-l-4 border-green-500 rounded p-3 text-green-800"
                          >
                            <div className="flex items-start gap-2">
                              <Eye className="h-4 w-4 text-green-500 mt-0.5 flex-shrink-0" />
                              {reasoning}
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>

                    <Separator />

                    {/* Unintentional Revelations - AMBER/ORANGE */}
                    <div>
                      <h4 className="font-semibold text-sm mb-3 flex items-center gap-2">
                        <div className="w-3 h-3 bg-amber-500 rounded-full"></div>
                        Unintentional Revelations
                      </h4>
                      <div className="space-y-2">
                        {selectedAnalysis.unintentionalRevelations.map((revelation, index) => (
                          <div
                            key={index}
                            className="text-sm bg-amber-50 border-l-4 border-amber-500 rounded p-3 text-amber-800"
                          >
                                                         <div className="flex items-start gap-2">
                               <Brain className="h-4 w-4 text-amber-500 mt-0.5 flex-shrink-0" />
                               {revelation}
                             </div>
                          </div>
                        ))}
                      </div>
                    </div>

                    {/* Risk Assessment */}
                    <div className="flex items-center justify-between">
                      <span className="font-semibold text-sm">Risk Level:</span>
                      <Badge className={getRiskColor(selectedAnalysis.riskLevel)}>
                        {selectedAnalysis.riskLevel.toUpperCase()}
                      </Badge>
                    </div>
                  </CardContent>
                </Card>
              </>
            ) : (
              <Card className="h-full flex items-center justify-center bg-white border border-gray-200 rounded-lg shadow-sm">
                <CardContent className="text-center py-12">
                  <Brain className="h-12 w-12 text-gray-400 mx-auto mb-4" />
                  <h3 className="text-lg font-semibold mb-2 text-gray-900">No Analysis Selected</h3>
                  <p className="text-gray-600">
                    Submit a prompt or select an analysis from the history to view detailed results
                  </p>
                </CardContent>
              </Card>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
