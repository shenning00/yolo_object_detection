# Contributing to YOLOv8 Object Detection Web Application

Thank you for your interest in contributing to this project! This document provides guidelines and instructions for contributing.

## 🚀 Quick Start

1. Fork the repository
2. Clone your fork: `git clone https://github.com/your-username/yolo_object_detection.git` (replace `your-username` with your GitHub username)
3. Create a feature branch: `git checkout -b feature/amazing-feature`
4. Make your changes
5. Test your changes
6. Commit and push
7. Open a Pull Request

## 📋 Development Setup

### Backend Development
```bash
cd backend
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
pytest  # Run tests
```

### Frontend Development
```bash
cd frontend
npm install
npm run dev
npm test  # Run tests
```

### Using Docker
```bash
# CPU version
docker-compose up -d

# GPU version
docker-compose -f docker-compose.gpu.yml up -d
```

## 🧪 Testing

### Backend Tests
- **Unit Tests**: `pytest tests/unit/`
- **Integration Tests**: `pytest tests/api/`
- **Performance Tests**: `pytest tests/api/test_performance_load.py`
- **Security Tests**: `pytest tests/api/test_security_validation.py`

### Frontend Tests
- **Component Tests**: `npm test`
- **E2E Tests**: `npm run test:e2e` (if available)
- **Linting**: `npm run lint`

### Coverage Requirements
- Backend: Minimum 80% test coverage
- Frontend: Minimum 70% test coverage

## 📝 Code Standards

### Backend (Python)
- Follow PEP 8 style guidelines
- Use type hints for all functions
- Document functions with docstrings
- Maximum line length: 88 characters (Black formatter)

```python
def detect_objects(
    image_path: str,
    confidence_threshold: float = 0.25,
    iou_threshold: float = 0.45
) -> List[Detection]:
    """
    Detect objects in an image using YOLOv8.
    
    Args:
        image_path: Path to the input image
        confidence_threshold: Minimum confidence for detections
        iou_threshold: IoU threshold for NMS
        
    Returns:
        List of Detection objects
    """
    # Implementation here
```

### Frontend (TypeScript/React)
- Use TypeScript strict mode
- Follow React functional components pattern
- Use proper prop types and interfaces
- Implement proper error boundaries

```typescript
interface DetectionResult {
  id: string;
  confidence: number;
  bbox: BoundingBox;
  class_name: string;
}

const DetectionComponent: React.FC<DetectionProps> = ({ 
  results 
}) => {
  // Component implementation
};
```

## 🔧 Commit Guidelines

### Commit Message Format
```
<type>(<scope>): <subject>

<body>

<footer>
```

### Types
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `style`: Code style changes (formatting, etc.)
- `refactor`: Code refactoring
- `test`: Adding or updating tests
- `chore`: Maintenance tasks

### Examples
```bash
feat(backend): add video processing endpoint
fix(frontend): resolve file upload progress issue
docs(api): update endpoint documentation
test(backend): add unit tests for detection service
```

## 🐛 Bug Reports

When reporting bugs, please include:

1. **Environment Information**
   - OS and version
   - Python version (backend)
   - Node.js version (frontend)
   - Docker version (if applicable)
   - GPU details (if applicable)

2. **Steps to Reproduce**
   - Clear, numbered steps
   - Sample code or configuration
   - Input files (if applicable)

3. **Expected vs Actual Behavior**
   - What you expected to happen
   - What actually happened
   - Screenshots or error messages

4. **Additional Context**
   - Logs or error output
   - Related issues or discussions

## ✨ Feature Requests

When requesting features, please include:

1. **Use Case**: Why is this feature needed?
2. **Proposed Solution**: How should it work?
3. **Alternatives Considered**: Other approaches you considered
4. **Additional Context**: Screenshots, mockups, or examples

## 📚 Documentation

### API Documentation
- Update OpenAPI specs in `backend/api/`
- Test all endpoints with examples
- Include error responses and status codes

### Code Documentation
- Document all public functions and classes
- Include usage examples
- Update README files for significant changes

### User Documentation
- Update main README for new features
- Add configuration examples
- Include troubleshooting guides

## 🔍 Code Review Process

### Before Submitting
1. **Test Locally**: Ensure all tests pass
2. **Lint Code**: Run linters and formatters
3. **Update Documentation**: Update relevant docs
4. **Self-Review**: Review your own changes first

### Review Criteria
- Code quality and style
- Test coverage
- Documentation completeness
- Security considerations
- Performance impact

### Addressing Feedback
- Respond to all review comments
- Make requested changes promptly
- Ask questions if feedback is unclear
- Request re-review after changes

## 🚀 Release Process

### Versioning
We use [Semantic Versioning](https://semver.org/):
- `MAJOR`: Breaking changes
- `MINOR`: New features, backward compatible
- `PATCH`: Bug fixes, backward compatible

### Release Checklist
- [ ] All tests passing
- [ ] Documentation updated
- [ ] Version numbers updated
- [ ] Changelog updated
- [ ] Security review completed

## 🤝 Community Guidelines

### Code of Conduct
- Be respectful and inclusive
- Provide constructive feedback
- Help newcomers get started
- Follow the project's technical guidelines

### Communication Channels
- **GitHub Issues**: Bug reports and feature requests
- **GitHub Discussions**: General questions and ideas
- **Pull Requests**: Code contributions

## 🏆 Recognition

Contributors will be recognized in:
- README acknowledgments section
- Release notes
- Contributors page

## ❓ Questions?

If you have questions about contributing:
1. Check existing documentation
2. Search closed issues and discussions
3. Open a new discussion with the `question` label
4. Join our community channels (if available)

---

Thank you for contributing to YOLOv8 Object Detection Web Application! 🎉